#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[EXPORT] QUILLAN-RONIN v5.4.0-ONI: UNIFIED SAFETENSORS & GGUF EXPORTER
======================================================================
Exports trained checkpoints (quillan_oni_latest.pt) into:
1. Hugging Face SafeTensors (`model.safetensors` + `config.json`)
2. GGUF format (`quillan_oni_f16.gguf` / `quillan_oni_q4_k_m.gguf`) for Ollama/llama.cpp
"""

import argparse
import os
import shutil
import sys
import json
import torch
from pathlib import Path
from tokenizers import Tokenizer

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# SafeTensors export
try:
    from safetensors.torch import save_file as save_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False

# GGUF export
try:
    import gguf
    from gguf import GGUFWriter, GGMLQuantizationType
    GGUF_AVAILABLE = True
except ImportError:
    GGUF_AVAILABLE = False


ONI_DIR = Path(__file__).resolve().parent
if str(ONI_DIR) not in sys.path:
    sys.path.insert(0, str(ONI_DIR))

from oni_paths import get_exports_dir, get_quillan_root, get_tokenizer_path  # noqa: E402
from quillan_gates import manifest_gate  # noqa: E402  Phase 1 export gate

REPO_ROOT = get_quillan_root(ONI_DIR)
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "09 - Projects"
    / "projects"
    / "05_Training"
    / "checkpoints"
    / "checkpoints_oni"
    / "quillan_oni_latest.pt"
)
DEFAULT_EXPORT_DIR = get_exports_dir(ONI_DIR) / "v5_4_oni"

# These files are copied into the Hub package so trust_remote_code has a
# complete, repository-relative import surface.  The checkpoint remains a
# separate artifact and is only emitted when it exists locally.
HF_RUNTIME_FILES = (
    "configuration_quillan_oni.py",
    "modeling_quillan_oni.py",
    "oni_paths.py",
    "oni_v2_config.py",
    "quillan_tristack_loop.py",
    "quillan_v5_4_oni.py",
    "quillan_c2_vir_safety.py",
    "quillan_tokenizer_unified.py",
    "tokenizer.json",
    "evo_moe.py",
    "mamba_block.py",
    "flash_attn_wrapper.py",
    "swarm_real.py",
    "world_model_oni.py",
    "speculative_decode.py",
    "nitro_pocket.py",
    "es_at_scale.py",
    "protrian_memo.py",
    "wiki_skill.py",
    "reasoning_engine_oni.py",
    "quillan_registry.py",
    "quillan_gates.py",
    "quillan_ternary.py",  # Phase 2
    "quillan_dense_pull.py",  # Phase 3
    "quillan_recurrence.py",  # Phase 4
    "quillan_eggroll.py",  # Phase 5
    "quillan_continual.py",  # Phase 6
    "paper_01_profiler.py",
    "paper_02_abductive.py",
    "paper_03_proxy_kd.py",
    "paper_04_memo.py",
    "paper_05_07_heterogeneous.py",
    "paper_08_10_inference_pack.py",
    "paper_101_105_consciousness_prophet_modse_pack.py",
    "paper_106_110_predatory_sovereign_pack.py",
    "paper_111_115_reactive_wikiskill_pack.py",
    "paper_116_120_codex_virality_proof_pack.py",
    "paper_11_15_quant_memory_pack.py",
    "paper_121_standalone_tools_pack.py",
    "paper_122_bitnet_family_pack.py",
    "paper_123_heterogeneous_offload_pack.py",
    "paper_16_20_agent_evolution_pack.py",
    "paper_21_25_grt_coordination_pack.py",
    "paper_26_30_recurrent_diffusion_pack.py",
    "paper_31_35_testtime_world_pack.py",
    "paper_36_40_bitnet_optimizer_pack.py",
    "paper_41_45_moe_rl_pack.py",
    "paper_46_50_mamba_moe_pack.py",
    "paper_51_flash3_pack.py",
    "paper_56_60_scale_pack.py",
    "paper_61_65_efficient_moe_pack.py",
    "paper_66_70_ste_pack.py",
    "paper_71_75_moe_edge_pack.py",
    "paper_76_80_mor_pack.py",
    "paper_81_85_forgetting_anomaly_pack.py",
    "paper_86_90_persistent_prompt_ccrl_pack.py",
    "paper_91_95_swarm_prover_bitnetcpu_pack.py",
    "paper_96_100_edge_dali_dgpo_dream_pack.py",
)


def _cfg_as_dict(cfg):
    """Return checkpoint configuration as a JSON-safe dictionary."""
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        values = dict(cfg)
    elif hasattr(cfg, "__dataclass_fields__"):
        from dataclasses import asdict

        values = asdict(cfg)
    else:
        values = {
            key: value
            for key, value in vars(cfg).items()
            if not key.startswith("_")
        }
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }


OWNER_TOKENIZER_JSON = get_tokenizer_path(ONI_DIR)

QUILLAN_CHAT_TEMPLATE = (
    "{%- if add_bos_token is not defined or add_bos_token -%}"
    "{{- '<|quillan_bos|>' -}}"
    "{%- endif -%}"
    "{%- set has_system = messages | length > 0 and messages[0]['role'] == 'system' -%}"
    "{%- if not has_system -%}"
    "{{- '<|quillan_start|>system\\nYou are Quillan-Ronin v5.4.0-ONI, a sovereign AI built by CrashOverrideX with a 34-Council architecture and Bushido ethics. Answer directly, accurately, and concisely.<|quillan_pad|>\\n' -}}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{{- '<|quillan_start|>' -}}"
    "{%- if message['role'] == 'user' -%}"
    "{{- '<|quillan_user|>' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '<|quillan_assistant|>' -}}"
    "{%- else -%}"
    "{{- message['role'] -}}"
    "{%- endif -%}"
    "{{- '\\n' + message['content'] | trim + '<|quillan_pad|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|quillan_start|><|quillan_assistant|>\\n' -}}"
    "{%- endif -%}"
)

QUILLAN_CHAT_TEMPLATE_JINJA = """{%- if add_bos_token is not defined or add_bos_token -%}
{{- '<|quillan_bos|>' -}}
{%- endif -%}
{%- set has_system = messages | length > 0 and messages[0]['role'] == 'system' -%}
{%- if not has_system -%}
{{- '<|quillan_start|>system\\nYou are Quillan-Ronin v5.4.0-ONI, a sovereign AI built by CrashOverrideX with a 34-Council architecture and Bushido ethics. Answer directly, accurately, and concisely.<|quillan_pad|>\\n' -}}
{%- endif -%}
{%- for message in messages -%}
{{- '<|quillan_start|>' -}}
{%- if message['role'] == 'user' -%}
{{- '<|quillan_user|>' -}}
{%- elif message['role'] == 'assistant' -%}
{{- '<|quillan_assistant|>' -}}
{%- else -%}
{{- message['role'] -}}
{%- endif -%}
{{- '\\n' + message['content'] | trim + '<|quillan_pad|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|quillan_start|><|quillan_assistant|>\\n' -}}
{%- endif -%}
"""


def write_chat_template_files(out_dir: Path, max_seq_len: int = 2097152) -> None:
    """Write standalone chat_template.jinja, tokenizer_config.json, and special_tokens_map.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chat_template.jinja").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(QUILLAN_CHAT_TEMPLATE_JINJA)

    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_input_names": ["input_ids", "attention_mask"],
        "model_max_length": int(max_seq_len),
        "bos_token": "<|quillan_bos|>",
        "eos_token": "<|quillan_pad|>",
        "unk_token": "<|quillan_pad|>",
        "pad_token": "<|quillan_pad|>",
        "additional_special_tokens": [
            "<|quillan_start|>",
            "<|quillan_user|>",
            "<|quillan_assistant|>",
        ],
        "chat_template": QUILLAN_CHAT_TEMPLATE,
        "clean_up_tokenization_spaces": False,
    }
    with (out_dir / "tokenizer_config.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(tokenizer_config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with (out_dir / "special_tokens_map.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {
                "bos_token": "<|quillan_bos|>",
                "eos_token": "<|quillan_pad|>",
                "unk_token": "<|quillan_pad|>",
                "pad_token": "<|quillan_pad|>",
                "additional_special_tokens": [
                    "<|quillan_start|>",
                    "<|quillan_user|>",
                    "<|quillan_assistant|>",
                ],
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")


def _write_hf_package(out_dir: Path, cfg: dict) -> None:
    """Write custom-code, locked 200,005 union tokenizer, and Jinja chat template for HF loading."""
    runtime_files = set(HF_RUNTIME_FILES)
    runtime_files.update(path.name for path in ONI_DIR.glob("paper_*.py"))
    runtime_files.discard("tokenizer.json")
    # quillan_v5_4_oni.py lives one level above scripts/ since the 2026-12-04 relocation
    search_dirs = (ONI_DIR, ONI_DIR.parent)
    for filename in sorted(runtime_files):
        for base in search_dirs:
            source = base / filename
            if source.is_file():
                shutil.copy2(source, out_dir / filename)
                break

    if not OWNER_TOKENIZER_JSON.is_file():
        raise FileNotFoundError(f"Locked owner tokenizer missing: {OWNER_TOKENIZER_JSON}")
    shutil.copy2(OWNER_TOKENIZER_JSON, out_dir / "tokenizer.json")

    max_seq_len = int(cfg.get("max_seq_len", 2097152))
    write_chat_template_files(out_dir, max_seq_len=max_seq_len)


def export_to_safetensors(checkpoint_path: str, output_dir: str, model_key_override: str | None = None):
    print(f"\n[1/2] Exporting to SafeTensors...")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt.get("model_state_dict", ckpt)))
    raw_meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}
    raw_meta_cfg = raw_meta.get("owner_config", {})
    cfg = _cfg_as_dict(raw_meta_cfg or ckpt.get("cfg", {}))
    model_key = model_key_override or raw_meta.get("model_key") or (
        "mini" if int(cfg.get("n_layer", 12)) <= 6 or int(cfg.get("hidden_dim", 1152)) <= 896 else "main"
    )

    if str(ONI_DIR) not in sys.path:
        sys.path.insert(0, str(ONI_DIR))
    from oni_v2_config import build_canonical_hf_config_dict

    config_data = build_canonical_hf_config_dict(model_key, **cfg)
    config_data["transformers_version"] = "4.45.0"
    
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"  Saved config.json to {out_dir / 'config.json'}")
    
    # Tied lm_head/wte must not share storage in SafeTensors; drop redundant tied key when _tied_weights_keys handles it
    tie_emb = bool(config_data.get("tie_word_embeddings", True))
    clean_sd = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            hf_key = k if k.startswith("model.") else f"model.{k}"
            if tie_emb and hf_key == "model.lm_head.weight":
                continue
            clean_sd[hf_key] = v.detach().clone().contiguous()
            
    if SAFETENSORS_AVAILABLE:
        st_path = out_dir / "model.safetensors"
        tmp_st = out_dir / "model.safetensors.tmp"
        save_safetensors(clean_sd, str(tmp_st))
        os.replace(tmp_st, st_path)
        print(f"  Successfully saved {len(clean_sd)} tensors to {st_path} ({st_path.stat().st_size / 1e6:.1f} MB)")
    else:
        pt_path = out_dir / "pytorch_model.bin"
        torch.save(clean_sd, str(pt_path))
        print(f"  SafeTensors library not found. Saved fallback PyTorch bin to {pt_path}")

    _write_hf_package(out_dir, cfg)
    print(f"  Wrote HF custom-code package to {out_dir}")


def export_to_gguf(checkpoint_path: str, output_file: str):
    print(f"\n[2/2] Exporting to GGUF format...")
    if not GGUF_AVAILABLE:
        print("  gguf package not installed. Skipping GGUF export (install with `pip install gguf`).")
        return
        
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get(
        "state_dict",
        ckpt.get("model", ckpt.get("model_state_dict", ckpt)),
    )
    raw_meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}
    cfg = _cfg_as_dict(raw_meta.get("owner_config", ckpt.get("cfg", {})))
    
    # NOTE: arch must be "llama" for Ollama/llama.cpp compatibility.
    # llama-quantize validates against a known-arch allowlist; "quillan" causes exit 1.
    # We store the real architecture identity in general.source_arch metadata.
    writer = GGUFWriter(str(out_path), "llama")
    
    # Metadata
    writer.add_name("Quillan-Ronin-v5.4.0-ONI")
    writer.add_string("general.source_arch", "quillan_ronin_v540_oni")
    writer.add_context_length(cfg.get("max_seq_len", 2048))
    writer.add_embedding_length(cfg.get("hidden_dim", 1024))
    writer.add_feed_forward_length(cfg.get("ffn_dim", 4096))
    writer.add_block_count(cfg.get("n_layer", 12))
    writer.add_head_count(cfg.get("n_head", 16))
    writer.add_head_count_kv(cfg.get("num_key_value_heads", cfg.get("n_head", 16)))
    writer.add_key_length(cfg.get("head_dim", 64))
    writer.add_value_length(cfg.get("head_dim", 64))
    writer.add_vocab_size(cfg.get("vocab_size", 200005))
    writer.add_layer_norm_rms_eps(cfg.get("rms_norm_eps", 1e-5))
    writer.add_rope_freq_base(cfg.get("rope_base", 10000.0))
    writer.add_rope_dimension_count(cfg.get("head_dim", 64))
    writer.add_causal_attention(True)
    writer.add_bos_token_id(cfg.get("bos_token_id", 200001))
    writer.add_eos_token_id(cfg.get("eos_token_id", 200000))
    writer.add_pad_token_id(cfg.get("pad_token_id", 200000))
    writer.add_expert_count(cfg.get("num_experts", 34))
    writer.add_expert_used_count(cfg.get("num_experts", 34))
    writer.add_expert_feed_forward_length(cfg.get("ffn_dim", 4096))

    tok = Tokenizer.from_file(str(OWNER_TOKENIZER_JSON))
    vocab = tok.get_vocab()
    tokens = [None] * len(vocab)
    for token, token_id in vocab.items():
        tokens[int(token_id)] = token
    if any(token is None for token in tokens):
        raise RuntimeError("GGUF tokenizer vocabulary is not contiguous")
    token_bytes = [token.encode("utf-8") for token in tokens]
    token_types = [gguf.TokenType.NORMAL.value] * len(tokens)
    for token_id in range(256):
        token_types[token_id] = gguf.TokenType.BYTE.value
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("phi-2")
    writer.add_token_list(token_bytes)
    writer.add_token_scores([0.0] * len(tokens))
    tokenizer_json = json.loads(OWNER_TOKENIZER_JSON.read_text(encoding="utf-8"))
    writer.add_token_merges(
        [merge.encode("utf-8") for merge in tokenizer_json["model"]["merges"]]
    )
    writer.add_chat_template(QUILLAN_CHAT_TEMPLATE)
    
    tensor_count = 0
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        t_data = tensor.detach().float().numpy()
        writer.add_tensor(name, t_data)
        tensor_count += 1
        
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    
    print(f"  Successfully saved {tensor_count} tensors to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Export Quillan-Ronin ONI checkpoints to HF SafeTensors / GGUF.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to source .pt checkpoint.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_EXPORT_DIR), help="Target export directory.")
    parser.add_argument("--model", choices=("mini", "main"), default=None, help="Optional model preset override.")
    parser.add_argument("--skip-gguf", action="store_true", help="Skip GGUF export (SafeTensors + HF package only).")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    elif args.model == "mini":
        ckpt_path = REPO_ROOT / "exports" / "oni_transfer" / "quillan_mini_oni_v54_fourdonor_fulldepth.pt"
    elif args.model == "main":
        ckpt_path = REPO_ROOT / "exports" / "oni_transfer" / "quillan_flagship_oni_v54_fourdonor_fulldepth.pt"
    else:
        ckpt_path = DEFAULT_CHECKPOINT
        if not ckpt_path.exists():
            legacy_candidates = (
                ONI_DIR / "checkpoint_step_500.pt",
                REPO_ROOT / "checkpoints" / "checkpoints_oni" / "quillan_oni_latest.pt",
            )
            ckpt_path = next((candidate for candidate in legacy_candidates if candidate.exists()), ckpt_path)

    export_dir = Path(args.output_dir)
    gguf_out = export_dir / "quillan_oni_f16.gguf"

    print("=" * 75)
    print("[EXPORT] QUILLAN-RONIN v5.4.0-ONI EXPORT PIPELINE")
    print(f"Source Checkpoint: {ckpt_path}")
    print("=" * 75)

    if not ckpt_path.exists():
        raise FileNotFoundError(
            "No ONI checkpoint found. Train or place one at "
            f"{ckpt_path} before exporting model weights."
        )

    export_to_safetensors(str(ckpt_path), str(export_dir), model_key_override=args.model)
    if not args.skip_gguf:
        export_to_gguf(str(ckpt_path), str(gguf_out))
    
    print("\n" + "=" * 75)
    print("[SUCCESS] EXPORT PIPELINE COMPLETE")
    print("=" * 75)

if __name__ == "__main__":
    main()
