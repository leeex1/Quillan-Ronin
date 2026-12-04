"""Transformers adapter for the native Quillan-Ronin ONI model."""

from typing import Any, Optional

import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_quillan_oni import QuillanOniConfig
    from .quillan_v5_4_oni import QuillanRoninOni as NativeQuillanRoninOni
except ImportError:
    from configuration_quillan_oni import QuillanOniConfig
    from quillan_v5_4_oni import QuillanRoninOni as NativeQuillanRoninOni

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


class QuillanOniForCausalLM(PreTrainedModel):
    """HF-compatible wrapper that preserves native ONI forward semantics."""

    config_class = QuillanOniConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _no_split_modules = ["UnrolledTransformerBlock"]
    _tied_weights_keys = ["model.lm_head.weight"]

    def __init__(self, config: QuillanOniConfig) -> None:
        super().__init__(config)
        core_cfg = config.to_core_config()
        if not (0 <= int(core_cfg.eos_token_id) < int(core_cfg.vocab_size)):
            raise ValueError(
                f"Invalid eos_token_id={core_cfg.eos_token_id} for vocab_size={core_cfg.vocab_size}"
            )
        self.model = NativeQuillanRoninOni(core_cfg)
        if int(self.model.wte.num_embeddings) != int(core_cfg.vocab_size):
            raise ValueError(
                f"Embedding rows ({self.model.wte.num_embeddings}) != vocab_size ({core_cfg.vocab_size})"
            )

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
        if not self.training:
            kwargs.setdefault("deliberation", False)
            kwargs.setdefault("compute_aux", False)
            kwargs.setdefault("return_aux", False)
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
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
        }

    def get_input_embeddings(self):
        return self.model.wte

    def set_input_embeddings(self, value) -> None:
        self.model.wte = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def tie_weights(self) -> None:
        self.model.lm_head.weight = self.model.wte.weight
