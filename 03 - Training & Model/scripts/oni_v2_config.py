#!/usr/bin/env python3
"""Quillan ONI v2 config — owner-locked Full-Depth GQA + 2/34/34 spec (2026-12-01).

Locks:
  - Tokenizer/vocab: 151,648 (151,643 Qwen2.5 base + 5 sovereign specials)
  - Context: 2,097,152 (2M locked deployment context)
  - Topology: 2x34x34 (Throne + ThroneSwarm + 34 Council clones + 34 Swarms + Tri-Stack GRU)
  - Mini: Full-Depth 24L GQA (896/4864/L24, 14Q/2KV, ~0.58B)
  - Flagship: Full-Depth 16L GQA (2048/8192/L16, 32Q/8KV, ~1.36B)
  - Synthesis: Closed-form 4-donor WSP (qwen + llama + bitnet + falcon), zero gradient/backprop
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from quillan_v5_4_oni import QuillanOniConfig

OWNER_VOCAB = 151648  # 151643 base + 5 sovereign specials
OWNER_CTX = 2097152  # 2M locked deployment context
OWNER_EOS_ID = 151643  # <|quillan_pad|> / eos
OWNER_BOS_ID = 151644  # <|quillan_bos|>
OWNER_PAD_ID = 151643  # <|quillan_pad|>
SOVEREIGN_SPECIAL_TOKENS: dict[str, int] = {
    "<|quillan_pad|>": 151643,
    "<|quillan_bos|>": 151644,
    "<|quillan_start|>": 151645,
    "<|quillan_user|>": 151646,
    "<|quillan_assistant|>": 151647,
}

LEAN_AUX_OVERRIDES: dict[str, Any] = {
    "use_evo_moe": False,
    "use_world_model": False,
    "use_test_time_world": False,
    "use_dream_diff": False,
    "use_ste_scaling": False,
    "use_moe_rl": False,
    "use_bitnet_optimizer": False,
    "use_swarm_prover_bitnet": False,
    "use_agent_evolution": False,
    "use_recurrent_diffusion": False,
    "use_phi_probe": False,
    "use_dgpo": False,
    "use_abductive": False,
    "use_proxy_kd": False,
    "use_grt": False,
    "use_early_probe": False,
    "use_mor": False,
    "use_mod": False,
    "use_diverse_moe": False,
    "use_diffusion_refiner": False,
    "use_speculative": False,
}

LLAMA3_ROPE_SCALING: dict[str, Any] = {
    "rope_type": "llama3",
    "factor": 32.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 8192,
}


def owner_config(model: str = "main") -> QuillanOniConfig:
    """Build ONI config with owner-locked vocab/context, Full-Depth GQA, and 2/34/34 graph."""
    if model == "mini":
        base = replace(
            QuillanOniConfig.mini_6l(),
            model_flavor="mini_0.6b_24l_gqa",
            hidden_dim=896,
            ffn_dim=4864,
            n_layer=24,
            n_head=14,
            num_key_value_heads=2,
            head_dim=64,
            rope_base=1000000.0,
            rope_style="half",
            rope_scaling=None,
            rms_norm_eps=1e-6,
        )
    elif model == "main":
        base = replace(
            QuillanOniConfig.main_12l(),
            model_flavor="flagship_1.4b_16l_gqa",
            hidden_dim=2048,
            ffn_dim=8192,
            n_layer=16,
            n_head=32,
            num_key_value_heads=8,
            head_dim=64,
            rope_base=500000.0,
            rope_style="half",
            rope_scaling=dict(LLAMA3_ROPE_SCALING),
            rms_norm_eps=1e-5,
        )
    else:
        raise ValueError(f"unknown model {model}")
    return replace(
        base,
        vocab_size=OWNER_VOCAB,
        bos_token_id=OWNER_BOS_ID,
        eos_token_id=OWNER_EOS_ID,
        pad_token_id=OWNER_PAD_ID,
        max_seq_len=OWNER_CTX,
        num_experts=34,
        router_mode="dense_pull",
        expert_rank=4,
        swarm_rank=4,
        prism_rank=16,
        num_dense_blocks=1,
        moe_expert_output_rms_norm=True,
        moe_routed_scaling_factor=0.005,
        use_tristack=True,
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
        **LEAN_AUX_OVERRIDES,
    )


def build_canonical_hf_config_dict(model: str = "main", **overrides: Any) -> dict[str, Any]:
    """Build an Ergo-grade, load-bearing HuggingFace config.json dictionary."""
    cfg = owner_config(model)
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    kv_heads = int(cfg.num_key_value_heads) if cfg.num_key_value_heads is not None else int(cfg.n_head)
    first_dense_ffn = (
        int(cfg.first_dense_intermediate_size)
        if cfg.first_dense_intermediate_size is not None
        else int(cfg.ffn_dim)
    )
    n_experts = int(cfg.num_experts)
    n_active_experts = n_experts if str(cfg.router_mode) == "dense_pull" else int(cfg.top_k)

    data: dict[str, Any] = {
        "architectures": ["QuillanOniForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_quillan_oni.QuillanOniConfig",
            "AutoModelForCausalLM": "modeling_quillan_oni.QuillanOniForCausalLM",
        },
        "model_type": "quillan_ronin_oni",
        "version": "5.4.0-oni",
        "model_flavor": str(cfg.model_flavor),
        "vocab_size": int(cfg.vocab_size),
        "bos_token_id": int(cfg.bos_token_id),
        "eos_token_id": int(cfg.eos_token_id),
        "pad_token_id": int(cfg.pad_token_id),
        "sovereign_special_tokens": dict(SOVEREIGN_SPECIAL_TOKENS),
        "hidden_size": int(cfg.hidden_dim),
        "intermediate_size": int(cfg.ffn_dim),
        "shared_intermediate_size": int(cfg.ffn_dim),
        "first_dense_intermediate_size": first_dense_ffn,
        "num_hidden_layers": int(cfg.n_layer),
        "num_dense_blocks": int(cfg.num_dense_blocks),
        "num_attention_heads": int(cfg.n_head),
        "num_key_value_heads": kv_heads,
        "head_dim": int(cfg.head_dim),
        "max_position_embeddings": int(cfg.max_seq_len),
        "rope_theta": float(cfg.rope_base),
        "rope_style": str(cfg.rope_style),
        "rope_scaling": cfg.rope_scaling,
        "local_attention_window": cfg.local_attention_window,
        "global_attention_every_n_layers": int(cfg.global_attention_every_n_layers),
        "couil_sparse_heads": bool(cfg.couil_sparse_heads),
        "couil_sparse_ratio": float(cfg.couil_sparse_ratio),
        "use_prefix_sliding": bool(cfg.use_prefix_sliding),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "hidden_act": "silu",
        "num_experts": n_experts,
        "num_experts_per_tok": n_active_experts,
        "moe_routing_method": str(cfg.router_mode),
        "router_mode": str(cfg.router_mode),
        "moe_load_balance_strategy": str(cfg.moe_load_balance_strategy),
        "moe_expert_rank": int(cfg.expert_rank),
        "moe_swarm_rank": int(cfg.swarm_rank),
        "moe_lora_alpha": float(cfg.lora_alpha),
        "moe_expert_output_rms_norm": bool(cfg.moe_expert_output_rms_norm),
        "moe_routed_scaling_factor": float(cfg.moe_routed_scaling_factor),
        "prism_rank": int(cfg.prism_rank),
        "sovereign_topology": {
            "format": "2x34x34",
            "sovereign_core_count": int(cfg.sovereign_core_count),
            "sovereign_units": ["quillan_core", "quillan_swarm"],
            "council_clone_count": int(cfg.council_clone_count),
            "council_swarm_count": int(cfg.council_swarm_count),
            "prism_vectors": 9,
            "prism_rank": int(cfg.prism_rank),
            "dual_finalizers": True,
        },
        "tristack_loop": {
            "enabled": bool(cfg.use_tristack),
            "recirculation": bool(getattr(cfg, "recirc_enabled", False)),
            "recirc_src_layer": int(getattr(cfg, "recirc_src_layer", -1)),
            "recirc_dst_layer": int(getattr(cfg, "recirc_dst_layer", -1)),
            "recirc_alpha": float(getattr(cfg, "recirc_alpha", 0.08)),
            "grt_recurrent_core": bool(cfg.use_grt),
            "grt_recurrence": int(cfg.grt_recurrence),
            "council_swarm_gru": bool(cfg.use_tristack),
            "gru_slots": n_experts,
            "gru_rank": int(cfg.swarm_rank),
        },
        "loop_config": {
            "core_start": 1,
            "core_end": max(1, int(cfg.n_layer) - 1),
            "num_passes": 1,
            "gate_rank": int(cfg.swarm_rank),
            "is_varloop": False,
            "loop_fabric": "tristack_recirc_grt_gru",
        },
        "lean_module_flags": {k: bool(getattr(cfg, k)) for k in LEAN_AUX_OVERRIDES},
        "quantization_config": {
            "quant_method": str(cfg.quantization_method),
            "weight_bits": float(cfg.quantization_bits),
            "activation_quant": str(cfg.activation_quant),
            "router_dtype": str(cfg.router_dtype),
            "packed_ternary": bool(cfg.use_packed_ternary),
            "ternary_planes": int(getattr(cfg, "ternary_planes", 1)),
            "ternary_group_size": int(getattr(cfg, "ternary_group_size", 65)),
            "hadamard_block": int(getattr(cfg, "ternary_hadamard_block", 0)),
            "hadamard_projections": str(getattr(cfg, "ternary_hadamard_projections", "all")),
            "hadamard_seed": int(getattr(cfg, "ternary_hadamard_seed", 0)),
            "scale_dtype": str(getattr(cfg, "ternary_scale_dtype", "float16")),
        },
        "final_logit_softcapping": cfg.final_logit_softcapping,
        "tie_word_embeddings": bool(cfg.tie_word_embeddings),
        "dtype": str(cfg.torch_dtype),
        "torch_dtype": str(cfg.torch_dtype),
        "use_cache": True,
        "body_carrier_mode": bool(cfg.body_carrier_mode),
        "donor_transfer_policy": {
            "law": "qwen + llama + bitnet + falcon = Quillan",
            "method": "closed_form_wsp_only",
            "backprop": False,
            "no_donor_runtime": True,
        },
    }
    return data


def write_canonical_config_json(model: str, out_path: Path, **overrides: Any) -> Path:
    """Atomically write the canonical HuggingFace-ready ONI config.json."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build_canonical_hf_config_dict(model, **overrides)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    return out


if __name__ == "__main__":
    for m in ("mini", "main"):
        c = owner_config(m)
        print(
            m,
            "flavor",
            c.model_flavor,
            "vocab",
            c.vocab_size,
            "ctx",
            c.max_seq_len,
            "hidden",
            c.hidden_dim,
            "ffn",
            c.ffn_dim,
            "layers",
            c.n_layer,
            "heads",
            f"{c.n_head}/{c.num_key_value_heads}",
            "prism_r",
            c.prism_rank,
            "experts",
            c.num_experts,
        )
