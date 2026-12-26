"""Transformers adapter for the native Quillan-Ronin ONI model."""

import inspect
from typing import Any, Optional

import torch
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_quillan_oni import QuillanOniConfig
    from .quillan_v5_4_oni import (
        QuillanRoninOni as NativeQuillanRoninOni,
        RotaryEmbedding,
        _HADAMARD_CACHE,
        _get_hadamard_matrix,
    )
except ImportError:
    from configuration_quillan_oni import QuillanOniConfig
    from quillan_v5_4_oni import (
        QuillanRoninOni as NativeQuillanRoninOni,
        RotaryEmbedding,
        _HADAMARD_CACHE,
        _get_hadamard_matrix,
    )

# Ensure HuggingFace dynamic_module_utils stages every sibling module on local/Hub loads
if False:  # pragma: no cover - static single-line `from .xxx import` manifest for transformers
    from .es_at_scale import *  # noqa: F403
    from .evo_moe import *  # noqa: F403
    from .flash_attn_wrapper import *  # noqa: F403
    from .mamba_block import *  # noqa: F403
    from .nitro_pocket import *  # noqa: F403
    from .oni_v2_config import *  # noqa: F403
    from .paper_01_profiler import *  # noqa: F403
    from .paper_02_abductive import *  # noqa: F403
    from .paper_03_proxy_kd import *  # noqa: F403
    from .paper_04_memo import *  # noqa: F403
    from .paper_05_07_heterogeneous import *  # noqa: F403
    from .paper_08_10_inference_pack import *  # noqa: F403
    from .paper_11_15_quant_memory_pack import *  # noqa: F403
    from .paper_16_20_agent_evolution_pack import *  # noqa: F403
    from .paper_21_25_grt_coordination_pack import *  # noqa: F403
    from .paper_26_30_recurrent_diffusion_pack import *  # noqa: F403
    from .paper_31_35_testtime_world_pack import *  # noqa: F403
    from .paper_36_40_bitnet_optimizer_pack import *  # noqa: F403
    from .paper_41_45_moe_rl_pack import *  # noqa: F403
    from .paper_46_50_mamba_moe_pack import *  # noqa: F403
    from .paper_51_flash3_pack import *  # noqa: F403
    from .paper_56_60_scale_pack import *  # noqa: F403
    from .paper_61_65_efficient_moe_pack import *  # noqa: F403
    from .paper_66_70_ste_pack import *  # noqa: F403
    from .paper_71_75_moe_edge_pack import *  # noqa: F403
    from .paper_76_80_mor_pack import *  # noqa: F403
    from .paper_81_85_forgetting_anomaly_pack import *  # noqa: F403
    from .paper_86_90_persistent_prompt_ccrl_pack import *  # noqa: F403
    from .paper_91_95_swarm_prover_bitnetcpu_pack import *  # noqa: F403
    from .paper_96_100_edge_dali_dgpo_dream_pack import *  # noqa: F403
    from .paper_101_105_consciousness_prophet_modse_pack import *  # noqa: F403
    from .paper_106_110_predatory_sovereign_pack import *  # noqa: F403
    from .paper_111_115_reactive_wikiskill_pack import *  # noqa: F403
    from .paper_116_120_codex_virality_proof_pack import *  # noqa: F403
    from .paper_121_standalone_tools_pack import *  # noqa: F403
    from .paper_122_bitnet_family_pack import *  # noqa: F403
    from .paper_123_heterogeneous_offload_pack import *  # noqa: F403
    from .protrian_memo import *  # noqa: F403
    from .quillan_tristack_loop import *  # noqa: F403
    from .speculative_decode import *  # noqa: F403
    from .swarm_real import *  # noqa: F403
    from .wiki_skill import *  # noqa: F403
    from .world_model_oni import *  # noqa: F403
    from .quillan_registry import *  # noqa: F403
    from .quillan_gates import *  # noqa: F403
    from .quillan_ternary import *  # noqa: F403  # Phase 2
    from .quillan_dense_pull import *  # noqa: F403  # Phase 3
    from .quillan_recurrence import *  # noqa: F403  # Phase 4
    from .quillan_eggroll import *  # noqa: F403  # Phase 5
    from .quillan_continual import *  # noqa: F403  # Phase 6
    from .oni_paths import *  # noqa: F403


class QuillanOniForCausalLM(PreTrainedModel, GenerationMixin):
    """HF-compatible wrapper that preserves native ONI forward semantics."""

    config_class = QuillanOniConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _no_split_modules = ["UnrolledTransformerBlock"]
    _tied_weights_keys = ["model.lm_head.weight"]
    all_tied_weights_keys = {"model.lm_head.weight": "model.wte.weight"}

    def __init__(self, config: QuillanOniConfig) -> None:
        super().__init__(config)
        core_cfg = config.to_core_config()
        self._core_cfg = core_cfg
        if not (0 <= int(core_cfg.eos_token_id) < int(core_cfg.vocab_size)):
            raise ValueError(
                f"Invalid eos_token_id={core_cfg.eos_token_id} for vocab_size={core_cfg.vocab_size}"
            )
        self.model = NativeQuillanRoninOni(core_cfg)
        sig = inspect.signature(self.model.forward)
        self._native_accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        self._native_forward_params = set(sig.parameters.keys())
        if int(self.model.wte.num_embeddings) != int(core_cfg.vocab_size):
            raise ValueError(
                f"Embedding rows ({self.model.wte.num_embeddings}) != vocab_size ({core_cfg.vocab_size})"
            )
        self._rebuild_non_persistent_buffers()

    @property
    def cfg(self):
        """Core config passthrough (2026-12-17 CCRL wiring fix).

        The runner sets training fields (ccrl_reward_weight, companions, ...) on ``model.cfg``; without this passthrough those
        setattr calls silently landed nowhere because the HF wrapper had
        no ``.cfg`` and the native core kept its defaults (CCRL weight
        stayed 0.0 in the approved probe). Returning the core's cfg makes
        wrapper and core share one config object.
        """
        return self.model.cfg

    @cfg.setter
    def cfg(self, value) -> None:
        self.model.cfg = value
        self._core_cfg = value


    def _rebuild_non_persistent_buffers(self) -> None:
        cfg = self._core_cfg
        with torch.device("cpu"):
            fresh_rope = RotaryEmbedding(
                cfg.head_dim,
                base=cfg.rope_base,
                max_seq_len=cfg.max_seq_len,
                style=getattr(cfg, "rope_style", "half"),
                rope_scaling=getattr(cfg, "rope_scaling", None),
            )
            for mod in self.modules():
                if getattr(mod, "hadamard_block", 0) > 0 and hasattr(mod, "_h_mat"):
                    key = (int(mod.hadamard_block), int(mod.hadamard_seed))
                    cached = _HADAMARD_CACHE.get(key)
                    if not (
                        isinstance(cached, torch.Tensor)
                        and cached.device.type != "meta"
                        and torch.isfinite(cached).all()
                        and float(cached.abs().max()) <= 1.01
                    ):
                        _HADAMARD_CACHE.pop(key, None)
                    mod._h_mat = _get_hadamard_matrix(mod.hadamard_block, seed=mod.hadamard_seed).clone()
                if hasattr(mod, "packed_cols") and hasattr(mod, "_g_offsets"):
                    mod._g_offsets = (torch.arange(int(mod.packed_cols), dtype=torch.long) * 243).unsqueeze(0)
                if hasattr(mod, "inv_freq") and hasattr(mod, "_built_len"):
                    mod.inv_freq = fresh_rope.inv_freq.clone()
                    mod._cos = torch.zeros(1)
                    mod._sin = torch.zeros(1)
                    mod._built_len = 0

    def to(self, *args: Any, **kwargs: Any):
        if not getattr(self, "_buffers_sanitized_post_load", False):
            self._rebuild_non_persistent_buffers()
            self._buffers_sanitized_post_load = True
        return super().to(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        del attention_mask
        if past_key_values is not None and not isinstance(past_key_values, (tuple, list)):
            past_key_values = None
            use_cache = False
        if not self.training:
            kwargs.setdefault("deliberation", False)
            kwargs.setdefault("compute_aux", True)  # Phase 1: eval forward == train forward
            kwargs.setdefault("return_aux", False)
        if not self._native_accepts_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in self._native_forward_params}
        native_result = self.model(
            input_ids,
            labels=labels,
            past_key_values=past_key_values,
            use_cache=bool(use_cache),
            **kwargs,
        )

        loss = None
        aux_loss = None
        if isinstance(native_result, tuple):
            logits = native_result[0]
            if labels is not None and len(native_result) >= 2:
                loss = native_result[1]
            if labels is not None and len(native_result) >= 3:
                aux_loss = native_result[2]
            # 2026-12-17 CCRL wiring fix: native train forward defaults
            # return_aux=True and returns (logits, ce, aux_dict), so the
            # training loss was pure CE and total_aux_loss (CCRL included)
            # only ever applied on the eval path (return_aux=False).
            # Training loss is now ce + total_aux_loss(aux), single-counted
            # in total_aux_loss; eval path already returns ce + total_aux.
            if (self.training and labels is not None
                    and isinstance(aux_loss, dict) and loss is not None):
                loss = loss + self.model.total_aux_loss(aux_loss)
            past = native_result[1] if use_cache and labels is None and len(native_result) >= 2 else None
        else:
            logits = native_result
            past = None

        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past,
        )
        if aux_loss is not None:
            output.aux_loss = aux_loss
        return output

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Any] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(past_key_values, (tuple, list)):
            input_ids = input_ids[:, -1:]
            use_cache = kwargs.get("use_cache", True)
        else:
            past_key_values = None
            use_cache = False
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
        }

    def get_input_embeddings(self):
        return self.model.wte

    def set_input_embeddings(self, value) -> None:
        self.model.wte = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        self.model.lm_head.weight = self.model.wte.weight
        self._rebuild_non_persistent_buffers()
