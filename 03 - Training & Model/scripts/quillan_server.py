#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QUILLAN-RONIN v5.4.0-ONI — SOVEREIGN LOCAL INFERENCE SERVER (ASGI)
==================================================================
Production OpenAI-compatible local HTTP inference server powered by Starlette & Uvicorn:
- Serves native full-depth QuillanRoninOni models (Quillan Mini 0.555B & Flagship 1.471B)
- Uses the locked 200,005-vocab four-donor tokenizer and unified Sovereign Chat Template
- Strictly local loopback binding (default 127.0.0.1:11435)
- Endpoints:
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions
    POST /v1/completions
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
import torch.nn.functional as F
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from tokenizers import Tokenizer

ONI_DIR = Path(__file__).resolve().parent
_TRAINING_DIR = ONI_DIR.parent
for _p in (str(ONI_DIR), str(_TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from oni_paths import (  # noqa: E402
    get_exports_dir,
    get_quillan_root,
    get_tokenizer_path,
    load_state_dict_checked,
)
from configuration_quillan_oni import QuillanOniConfig  # noqa: E402
from quillan_c2_vir_safety import QuillanC2VirSafety  # noqa: E402
from quillan_v5_4_oni import QuillanRoninOni  # noqa: E402

REPO_ROOT = get_quillan_root(ONI_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [SOVEREIGN-SERVER] %(message)s")
logger = logging.getLogger("quillan_server")

EXPORTS_DIR = get_exports_dir(ONI_DIR)
TOKENIZER_PATH = get_tokenizer_path(ONI_DIR)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mini": {
        "model_id": "quillan-mini-v5.4-oni",
        "ckpt": EXPORTS_DIR / "oni_transfer" / "quillan_mini_oni_v54_fourdonor_fulldepth.pt",
        "config": EXPORTS_DIR / "oni_transfer" / "config_mini.json",
    },
    "flagship": {
        "model_id": "quillan-flagship-v5.4-oni",
        "ckpt": EXPORTS_DIR / "oni_transfer" / "quillan_flagship_oni_v54_fourdonor_fulldepth.pt",
        "config": EXPORTS_DIR / "oni_transfer" / "config_flagship.json",
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Quillan-Ronin v5.4.0-ONI, a sovereign AI built by CrashOverrideX "
    "with a 34-Council architecture and Bushido ethics. Answer directly, accurately, and concisely."
)
EOS_ID = 200000  # <|quillan_pad|> anchored to turn-stop EOS


def get_safe_device() -> str:
    """Validate CUDA compute capability (reject pre-sm_75 GPUs unsupported by PyTorch build)."""
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            if major > 7 or (major == 7 and minor >= 5):
                return "cuda"
            logger.warning(
                f"GPU sm_{major}{minor} < sm_75 unsupported by current PyTorch build; using CPU."
            )
        except Exception as exc:
            logger.warning(f"CUDA check failed: {exc}; using CPU.")
    return "cpu"


def render_sovereign_chat_prompt(messages: List[Dict[str, str]]) -> str:
    """Format OpenAI-style messages into the anchored Quillan v5.4.0-ONI chat layout."""
    normalized = list(messages)
    if not normalized or normalized[0].get("role") != "system":
        normalized.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    parts: List[str] = ["<|quillan_bos|>"]
    for msg in normalized:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if role == "user":
            role_tag = "<|quillan_user|>"
        elif role == "assistant":
            role_tag = "<|quillan_assistant|>"
        else:
            role_tag = role
        parts.append(f"<|quillan_start|>{role_tag}\n{content}<|quillan_pad|>\n")
    parts.append("<|quillan_start|><|quillan_assistant|>\n")
    return "".join(parts)


class ModelEngine:
    """Manages native v5.4.0-ONI model weights, locked 200,005 tokenizer, and KV generation."""

    def __init__(self, model_key: str = "mini", device: Optional[str] = None):
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown model_key={model_key!r}; expected 'mini' or 'flagship'")
        self.model_key = model_key
        spec = MODEL_SPECS[model_key]
        self.model_id: str = spec["model_id"]
        self.ckpt_path: Path = spec["ckpt"]
        self.config_path: Path = spec["config"]
        self.device = device or get_safe_device()

        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Owner tokenizer not found: {TOKENIZER_PATH}")
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Config JSON not found: {self.config_path}")

        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        hf_cfg = QuillanOniConfig.from_json_file(str(self.config_path))
        self.core_cfg = hf_cfg.to_core_config()

        dtype = torch.float32 if self.device == "cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.model = QuillanRoninOni(self.core_cfg).to(device=self.device, dtype=dtype).eval()
        ck = torch.load(str(self.ckpt_path), map_location=self.device, weights_only=False)
        state_dict = ck.get("state_dict", ck.get("model", ck.get("model_state_dict", ck)))
        load_sd = {
            k: (v if not v.is_floating_point() else (v.to(torch.float16) if "weight_scale" in k else v.to(dtype)))
            for k, v in state_dict.items()
        }
        load_state_dict_checked(
            self.model,
            load_sd,
            strict=True,
            logger=logger,
            context=f"quillan_server:{self.model_id}",
        )
        self.model.lm_head.weight = self.model.wte.weight
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"Loaded {self.model_id} on {self.device} ({self.param_count:,} params, "
            f"vocab={self.core_cfg.vocab_size}, ctx={self.core_cfg.max_seq_len}, "
            f"experts={self.core_cfg.num_experts}, router={self.core_cfg.router_mode})"
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.12,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Autoregressive KV-cached generation using native QuillanRoninOni."""
        t0 = time.time()
        stop_sequences = list(stop) if stop else ["<|quillan_pad|>", "<|quillan_start|>", "<|im_end|>"]
        max_tokens = max(1, min(int(max_tokens), 2048))
        temperature = max(0.0, min(float(temperature), 1.5))
        top_p = max(0.1, min(float(top_p), 1.0))
        top_k = max(1, min(int(top_k), 200))

        enc = self.tokenizer.encode(prompt, add_special_tokens=False)
        input_ids = [int(i) for i in enc.ids][-4096:]
        prompt_len = len(input_ids)
        generated_ids: List[int] = []
        eos_id = int(getattr(self.core_cfg, "eos_token_id", EOS_ID))

        inp = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        logits, kv_cache = self.model(
            inp,
            deliberation=False,
            compute_aux=False,
            return_aux=False,
            use_cache=True,
        )
        finish_reason = "length"

        for _ in range(max_tokens):
            curr_logits = logits[0, -1, :].float().clone()
            if repetition_penalty > 1.0 and generated_ids:
                for tid in set(generated_ids[-48:]):
                    val = curr_logits[tid]
                    curr_logits[tid] = val * repetition_penalty if val < 0 else val / repetition_penalty

            if temperature <= 0.05:
                next_tok = int(torch.argmax(curr_logits).item())
            else:
                scaled = curr_logits / temperature
                if top_k > 0:
                    topk_v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < topk_v[-1]] = float("-inf")
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                remove_mask[..., 0] = False
                scaled[sorted_indices[remove_mask]] = float("-inf")
                probs = F.softmax(scaled, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())

            if next_tok == eos_id:
                finish_reason = "stop"
                break

            generated_ids.append(next_tok)
            curr_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            if any(seq in curr_text for seq in stop_sequences):
                finish_reason = "stop"
                break

            inp_single = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            logits, kv_cache = self.model(
                inp_single,
                past_key_values=kv_cache,
                deliberation=False,
                compute_aux=False,
                return_aux=False,
                use_cache=True,
            )

        elapsed = time.time() - t0
        output_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        for seq in stop_sequences:
            if seq in output_text:
                output_text = output_text.split(seq)[0]

        inp_last_hidden = None
        last_fused = getattr(self.model, "_last_fused", None)
        covenant_audit = QuillanC2VirSafety.audit_hidden(self.model, last_fused)

        return {
            "text": output_text.strip(),
            "prompt_tokens": prompt_len,
            "completion_tokens": len(generated_ids),
            "total_tokens": prompt_len + len(generated_ids),
            "finish_reason": finish_reason,
            "latency_sec": round(elapsed, 3),
            "tokens_per_sec": round(len(generated_ids) / max(elapsed, 1e-4), 2),
            "safety": covenant_audit,
        }


ENGINES: Dict[str, ModelEngine] = {}
DEFAULT_MODEL_KEY = "mini"
INFERENCE_LOCK = asyncio.Lock()


def _resolve_engine(requested_model: Optional[str]) -> ModelEngine:
    if requested_model:
        req = str(requested_model).strip().lower()
        for key, spec in MODEL_SPECS.items():
            if req == key or req == spec["model_id"]:
                if key in ENGINES:
                    return ENGINES[key]
                # Lazy load requested model on demand if both checkpoints exist
                ENGINES[key] = ModelEngine(model_key=key)
                return ENGINES[key]
    return ENGINES[DEFAULT_MODEL_KEY]


async def health_handler(request):
    if not ENGINES:
        return JSONResponse({"status": "initializing", "state": "not_ready"}, status_code=503)
    primary = ENGINES[DEFAULT_MODEL_KEY]
    return JSONResponse(
        {
            "status": "healthy",
            "state": "ready",
            "model": primary.model_id,
            "loaded_models": [eng.model_id for eng in ENGINES.values()],
            "device": primary.device,
            "parameters": primary.param_count,
            "vocab_size": int(primary.core_cfg.vocab_size),
            "max_seq_len": int(primary.core_cfg.max_seq_len),
            "num_experts": int(primary.core_cfg.num_experts),
            "router_mode": str(primary.core_cfg.router_mode),
        }
    )


async def models_handler(request):
    data = []
    for key, spec in MODEL_SPECS.items():
        if spec["ckpt"].is_file():
            data.append(
                {
                    "id": spec["model_id"],
                    "alias": key,
                    "object": "model",
                    "owned_by": "quillan-sovereign",
                    "loaded": key in ENGINES,
                }
            )
    return JSONResponse({"object": "list", "data": data})


async def chat_completions_handler(request):
    if not ENGINES:
        return JSONResponse({"error": "Model engine initializing"}, status_code=503)
    try:
        body = await request.json()
    except Exception as exc:
        return JSONResponse({"error": f"Invalid JSON: {exc}"}, status_code=400)

    messages = body.get("messages", [])
    if not messages:
        return JSONResponse({"error": "Field 'messages' is required."}, status_code=400)

    latest_user = next(
        (str(m.get("content", "")) for m in reversed(messages) if str(m.get("role", "")).lower() == "user"),
        "",
    )
    safety_gate = QuillanC2VirSafety.check_input(latest_user)
    if not safety_gate["allowed"]:
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model") or MODEL_SPECS[DEFAULT_MODEL_KEY]["model_id"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": safety_gate["refusal_text"]},
                        "finish_reason": "content_filter",
                    }
                ],
                "safety": safety_gate,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )

    async with INFERENCE_LOCK:
        engine = _resolve_engine(body.get("model"))
        rendered_prompt = render_sovereign_chat_prompt(messages)
        res = await asyncio.to_thread(
            engine.generate,
            prompt=rendered_prompt,
            max_tokens=body.get("max_tokens", 256),
            temperature=body.get("temperature", 0.0),
            top_p=body.get("top_p", 0.9),
            top_k=body.get("top_k", 40),
            repetition_penalty=body.get("repetition_penalty", 1.12),
            stop=body.get("stop"),
        )

    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": engine.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": res["finish_reason"],
                }
            ],
            "safety": {"covenant": "C2-VIR-CLEARED", **res.get("safety", {})},
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
            },
        }
    )


async def completions_handler(request):
    if not ENGINES:
        return JSONResponse({"error": "Model engine initializing"}, status_code=503)
    try:
        body = await request.json()
    except Exception as exc:
        return JSONResponse({"error": f"Invalid JSON: {exc}"}, status_code=400)

    async with INFERENCE_LOCK:
        engine = _resolve_engine(body.get("model"))
        res = await asyncio.to_thread(
            engine.generate,
            prompt=str(body.get("prompt", "")),
            max_tokens=body.get("max_tokens", 256),
            temperature=body.get("temperature", 0.0),
            top_p=body.get("top_p", 0.9),
            top_k=body.get("top_k", 40),
            repetition_penalty=body.get("repetition_penalty", 1.12),
            stop=body.get("stop"),
        )

    return JSONResponse(
        {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": engine.model_id,
            "choices": [
                {
                    "text": res["text"],
                    "index": 0,
                    "finish_reason": res["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
            },
        }
    )


routes = [
    Route("/health", health_handler, methods=["GET"]),
    Route("/v1/models", models_handler, methods=["GET"]),
    Route("/v1/chat/completions", chat_completions_handler, methods=["POST"]),
    Route("/v1/completions", completions_handler, methods=["POST"]),
]
app = Starlette(routes=routes)


def run_server(host: str = "127.0.0.1", port: int = 11435, model: str = "mini"):
    global DEFAULT_MODEL_KEY
    DEFAULT_MODEL_KEY = model
    print("=" * 72, flush=True)
    print(f"QUILLAN-RONIN v5.4.0-ONI — SOVEREIGN LOCAL INFERENCE SERVER", flush=True)
    print(f"Binding: http://{host}:{port}/v1 | Default model: {MODEL_SPECS[model]['model_id']}", flush=True)
    print("=" * 72, flush=True)
    ENGINES[model] = ModelEngine(model_key=model)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quillan-Ronin v5.4.0-ONI Local Inference Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=11435, help="Port (default 11435)")
    parser.add_argument("--model", choices=("mini", "flagship"), default="mini", help="Default loaded model")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, model=args.model)
