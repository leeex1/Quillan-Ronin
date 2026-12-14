#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast, path-agnostic CPU CI smoke suite for Quillan-Ronin v5.4.0-ONI.

Target runtime: <15s on CPU with zero heavy checkpoint downloads.
Covers:
  1. Portable root resolution (`oni_paths.py`: relative fallback + QUILLAN_ROOT override).
  2. Canonical EGGROLL / LoRA rank alignment between `quillan_v5_4_oni.py` and `oni_v2_config.py`.
  3. Tiny random-init `QuillanRoninOni` forward-pass shape, finiteness, and `assert_finite_logits` guard.
  4. `BitLinear` STE ternary identity (`{-1, 0, +1}` scaled weights + non-zero STE gradient flow).
  5. `dense_pull` vs `gumbel_topk` routing stability and agreement on shared weights.
  6. `get_paper_wiring_registry()` structured dump (loaded vs degraded packs + core modules).
  7. `load_state_dict_checked()` explicit missing/unexpected key reporting.
  8. Optional local v5.5 200,005-token union tokenizer round-trip (skips cleanly if absent).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = _REPO_ROOT / "03 - Training & Model"
_SCRIPTS_DIR = _TRAINING_DIR / "scripts"

for _p in (str(_TRAINING_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import oni_paths  # noqa: E402
import oni_v2_config  # noqa: E402
from quillan_v5_4_oni import (  # noqa: E402
    BitLinear,
    CouncilExpertSwarm,
    QuillanOniConfig,
    QuillanRoninOni,
    _weight_quant,
    get_paper_wiring_registry,
)


def _tiny_oni_config(router_mode: str = "dense_pull", **overrides) -> QuillanOniConfig:
    """Build a tiny, CPU-fast ONI config with lean aux modules for smoke testing."""
    cfg_kwargs = dict(oni_v2_config.LEAN_AUX_OVERRIDES)
    cfg_kwargs.update(
        model_flavor="ci_smoke_tiny",
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=0,
        pad_token_id=0,
        max_seq_len=32,
        hidden_dim=64,
        ffn_dim=128,
        n_layer=2,
        n_head=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        top_k=2,
        router_mode=router_mode,
        expert_rank=oni_v2_config.CANONICAL_EXPERT_RANK,
        swarm_rank=oni_v2_config.CANONICAL_SWARM_RANK,
        lora_alpha=oni_v2_config.CANONICAL_LORA_ALPHA,
        prism_rank=8,
        num_dense_blocks=1,
        use_tristack=False,
        grad_checkpoint=False,
        device="cpu",
        assert_finite_logits=True,
    )
    cfg_kwargs.update(overrides)
    return QuillanOniConfig(**cfg_kwargs)


def test_oni_paths_root_resolution_and_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("QUILLAN_ROOT", raising=False)
    resolved = oni_paths.get_quillan_root()
    assert resolved == _REPO_ROOT
    assert (resolved / "03 - Training & Model").is_dir()
    assert oni_paths.get_scripts_dir() == _SCRIPTS_DIR

    # Valid QUILLAN_ROOT override
    fake_root = tmp_path / "custom_quillan"
    (fake_root / "03 - Training & Model").mkdir(parents=True)
    monkeypatch.setenv("QUILLAN_ROOT", str(fake_root))
    assert oni_paths.get_quillan_root() == fake_root.resolve()
    assert oni_paths.get_exports_dir() == fake_root.resolve() / "exports"

    # Invalid QUILLAN_ROOT raises a clear FileNotFoundError
    missing_root = tmp_path / "does_not_exist_quillan"
    monkeypatch.setenv("QUILLAN_ROOT", str(missing_root))
    with pytest.raises(FileNotFoundError, match="QUILLAN_ROOT"):
        oni_paths.get_quillan_root()


def test_canonical_rank_alignment_code_and_config() -> None:
    base_cfg = QuillanOniConfig()
    mini_cfg = oni_v2_config.owner_config("mini")
    main_cfg = oni_v2_config.owner_config("main")
    swarm = CouncilExpertSwarm(dim=32)

    assert base_cfg.expert_rank == oni_v2_config.CANONICAL_EXPERT_RANK == 4
    assert base_cfg.swarm_rank == oni_v2_config.CANONICAL_SWARM_RANK == 4
    assert base_cfg.lora_alpha == oni_v2_config.CANONICAL_LORA_ALPHA == 16.0
    assert swarm.rank == oni_v2_config.CANONICAL_SWARM_RANK == 4

    for cfg in (mini_cfg, main_cfg):
        assert cfg.expert_rank == base_cfg.expert_rank == 4
        assert cfg.swarm_rank == base_cfg.swarm_rank == 4
        assert cfg.lora_alpha == base_cfg.lora_alpha == 16.0
        assert cfg.prism_rank == oni_v2_config.CANONICAL_PRISM_RANK == 16


def test_tiny_oni_forward_shape_and_finiteness() -> None:
    torch.manual_seed(42)
    cfg = _tiny_oni_config(router_mode="dense_pull", assert_finite_logits=True)
    model = QuillanRoninOni(cfg).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 8), dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, compute_aux=False)

    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    # Verify the explicit finite guard catches injected NaN logits
    with torch.no_grad():
        orig_weight = model.wte.weight.data.clone()
        model.wte.weight.data[0, 0] = float("nan")
        nan_ids = torch.zeros((1, 4), dtype=torch.long)
        with pytest.raises(RuntimeError, match="non-finite logits"):
            model(nan_ids, compute_aux=False, assert_finite_logits=True)
        model.wte.weight.data.copy_(orig_weight)


def test_bitlinear_ste_ternary_identity() -> None:
    torch.manual_seed(7)
    layer = BitLinear(32, 16, bias=True, quantize_act=True, quantize_weight=True)

    # 1. Ternary identity: rescaled quantized weights live strictly in {-1, 0, +1}
    w = layer.weight
    scale = 1.0 / w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    w_q = _weight_quant(w)
    trits = torch.round(w_q * scale)
    unique_vals = set(trits.detach().cpu().flatten().tolist())
    assert unique_vals.issubset({-1.0, 0.0, 1.0})

    # 2. Forward finiteness + STE backward gradient flow
    x = torch.randn(2, 5, 32, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 5, 16)
    assert torch.isfinite(y).all()

    loss = y.pow(2).mean()
    loss.backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.abs().sum().item() > 0.0
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dense_pull_vs_gumbel_topk_routing_stability() -> None:
    torch.manual_seed(123)
    cfg_dense = _tiny_oni_config(router_mode="dense_pull", assert_finite_logits=True)
    cfg_topk = _tiny_oni_config(router_mode="gumbel_topk", top_k=2, assert_finite_logits=True)

    m_dense = QuillanRoninOni(cfg_dense).eval()
    m_topk = QuillanRoninOni(cfg_topk).eval()
    missing, unexpected = oni_paths.load_state_dict_checked(
        m_topk, m_dense.state_dict(), strict=True, context="ci_routing_parity"
    )
    assert missing == [] and unexpected == []

    input_ids = torch.randint(0, cfg_dense.vocab_size, (2, 6), dtype=torch.long)
    with torch.no_grad():
        logits_dense = m_dense(input_ids, compute_aux=False)
        logits_topk = m_topk(input_ids, compute_aux=False)

    assert logits_dense.shape == logits_topk.shape == (2, 6, cfg_dense.vocab_size)
    assert torch.isfinite(logits_dense).all()
    assert torch.isfinite(logits_topk).all()

    # With shared trunk & tiny routed scaling factor (0.05), both routing modes
    # must remain closely aligned and numerically stable.
    max_diff = (logits_dense - logits_topk).abs().max().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        logits_dense.flatten(1), logits_topk.flatten(1), dim=-1
    ).mean().item()
    assert max_diff < 5.0, f"Unexpectedly large routing divergence: max_diff={max_diff}"
    assert cos_sim > 0.90, f"Routing modes diverged excessively: cos_sim={cos_sim:.4f}"


def test_paper_wiring_registry_dump() -> None:
    torch.manual_seed(0)
    cfg = _tiny_oni_config(router_mode="dense_pull")
    model = QuillanRoninOni(cfg).eval()
    with torch.no_grad():
        _ = model(torch.randint(0, cfg.vocab_size, (1, 4)), compute_aux=False)

    reg = get_paper_wiring_registry(model=model)
    # Must be cleanly JSON-serializable
    encoded = json.dumps(reg)
    assert len(encoded) > 100

    summary = reg["summary"]
    assert summary["total_packs"] == len(reg["packs"])
    assert summary["total_packs"] >= 30
    assert summary["loaded_packs"] + summary["degraded_packs"] == summary["total_packs"]

    for pack_info in reg["packs"].values():
        assert pack_info["status"] in ("loaded", "degraded")
        assert isinstance(pack_info["loaded"], bool)

    assert "evo_moe" in reg["core_modules"]
    assert isinstance(reg["model_fired_modules"], list)


def test_load_state_dict_checked_reports_missing_and_unexpected() -> None:
    mod = nn.Linear(4, 4, bias=True)
    bad_sd = {"weight": torch.zeros(4, 4), "extra_unexpected_key": torch.zeros(1)}

    with pytest.raises(RuntimeError, match="missing=1.*unexpected=1"):
        oni_paths.load_state_dict_checked(mod, bad_sd, strict=True, context="unit_test")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        missing, unexpected = oni_paths.load_state_dict_checked(
            mod, bad_sd, strict=False, context="unit_test"
        )
    assert missing == ["bias"]
    assert unexpected == ["extra_unexpected_key"]
    assert len(caught) == 1
    assert "missing=1" in str(caught[0].message)
    assert "unexpected=1" in str(caught[0].message)


def test_v55_union_tokenizer_roundtrip() -> None:
    tok_path = oni_paths.get_tokenizer_path()
    if not tok_path.is_file():
        pytest.skip(f"Local v5.5 union tokenizer not present at {tok_path}")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == oni_v2_config.OWNER_VOCAB == 200005

    for special_tok, expected_id in oni_v2_config.SOVEREIGN_SPECIAL_TOKENS.items():
        assert tok.token_to_id(special_tok) == expected_id

    sample = "Quillan-Ronin v5.4.0-ONI: sum(x_i^2) = 42; def f(n): return n * 2"
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert len(ids) > 0
    assert all(0 <= i < 200005 for i in ids)
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded.strip() == sample
