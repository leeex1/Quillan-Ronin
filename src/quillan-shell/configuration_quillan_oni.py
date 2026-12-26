"""Transformers configuration adapter for Quillan-Ronin v5.4 ONI."""

from dataclasses import fields
from typing import Any

from transformers import PretrainedConfig


class QuillanOniConfig(PretrainedConfig):
    """Serializable Transformers config backed by the native ONI dataclass."""

    model_type = "quillan_ronin_oni"

    def __init__(self, **kwargs: Any) -> None:
        aliases = {
            "hidden_size": "hidden_dim",
            "intermediate_size": "ffn_dim",
            "num_hidden_layers": "n_layer",
            "num_attention_heads": "n_head",
            "max_position_embeddings": "max_seq_len",
            "rope_theta": "rope_base",
            "moe_routing_method": "router_mode",
            "moe_expert_rank": "expert_rank",
            "moe_swarm_rank": "swarm_rank",
            "moe_lora_alpha": "lora_alpha",
        }
        for source, target in aliases.items():
            if target not in kwargs and source in kwargs:
                kwargs[target] = kwargs[source]

        # Unpack structured Ergo-grade nested blocks into flat CoreConfig attributes
        # while preserving the raw nested dicts on the PretrainedConfig instance.
        q_cfg = kwargs.pop("quantization_config", None)
        if q_cfg is not None and not isinstance(q_cfg, dict):
            raise ValueError(f"quantization_config must be dict or absent, got {type(q_cfg).__name__}")
        if isinstance(q_cfg, dict):
            kwargs.setdefault("quantization_method", q_cfg.get("quant_method", "bitnet_158"))
            kwargs.setdefault("quantization_bits", q_cfg.get("weight_bits", 1.58))
            kwargs.setdefault("activation_quant", q_cfg.get("activation_quant", "int8"))
            kwargs.setdefault("router_dtype", q_cfg.get("router_dtype", "float32"))
            kwargs.setdefault("use_packed_ternary", q_cfg.get("packed_ternary", False))
            if "ternary_planes" in q_cfg:
                kwargs.setdefault("ternary_planes", q_cfg["ternary_planes"])
            if "ternary_group_size" in q_cfg:
                kwargs.setdefault("ternary_group_size", q_cfg["ternary_group_size"])
            if "hadamard_block" in q_cfg:
                kwargs.setdefault("ternary_hadamard_block", q_cfg["hadamard_block"])
            if "hadamard_projections" in q_cfg:
                kwargs.setdefault("ternary_hadamard_projections", q_cfg["hadamard_projections"])
            if "hadamard_seed" in q_cfg:
                kwargs.setdefault("ternary_hadamard_seed", q_cfg["hadamard_seed"])
            if "scale_dtype" in q_cfg:
                kwargs.setdefault("ternary_scale_dtype", q_cfg["scale_dtype"])

        topo_cfg = kwargs.get("sovereign_topology")
        if isinstance(topo_cfg, dict):
            kwargs.setdefault("sovereign_core_count", topo_cfg.get("sovereign_core_count", 2))
            kwargs.setdefault("council_clone_count", topo_cfg.get("council_clone_count", 34))
            kwargs.setdefault("council_swarm_count", topo_cfg.get("council_swarm_count", 34))
            if "prism_rank" in topo_cfg:
                kwargs.setdefault("prism_rank", topo_cfg["prism_rank"])

        tri_cfg = kwargs.get("tristack_loop")
        if isinstance(tri_cfg, dict):
            kwargs.setdefault("use_tristack", tri_cfg.get("enabled", True))
            kwargs.setdefault("recirc_enabled", tri_cfg.get("recirculation", False))
            if "recirc_src_layer" in tri_cfg:
                kwargs.setdefault("recirc_src_layer", tri_cfg["recirc_src_layer"])
            if "recirc_dst_layer" in tri_cfg:
                kwargs.setdefault("recirc_dst_layer", tri_cfg["recirc_dst_layer"])
            if "recirc_alpha" in tri_cfg:
                kwargs.setdefault("recirc_alpha", tri_cfg["recirc_alpha"])
            kwargs.setdefault("use_grt", tri_cfg.get("grt_recurrent_core", True))
            kwargs.setdefault("grt_recurrence", tri_cfg.get("grt_recurrence", 2))

        lean_cfg = kwargs.get("lean_module_flags")
        if isinstance(lean_cfg, dict):
            for lk, lv in lean_cfg.items():
                kwargs.setdefault(lk, lv)

        try:
            from .quillan_v5_4_oni import QuillanOniConfig as CoreConfig
        except ImportError:
            from quillan_v5_4_oni import QuillanOniConfig as CoreConfig

        core_defaults = CoreConfig()
        core_fields = {field.name for field in fields(CoreConfig)}
        core_values = {}
        for name in core_fields:
            core_values[name] = kwargs.pop(name, getattr(core_defaults, name))

        kwargs.setdefault("bos_token_id", core_values["bos_token_id"])
        kwargs.setdefault("eos_token_id", core_values["eos_token_id"])
        kwargs.setdefault("pad_token_id", core_values["pad_token_id"])
        kwargs.setdefault("tie_word_embeddings", core_values["tie_word_embeddings"])

        for rkey in ("rope_scaling", "rope_parameters"):
            rd = kwargs.get(rkey)
            if isinstance(rd, dict) and str(rd.get("rope_type", "")).lower() == "longrope":
                if "short_factor" in rd and "long_factor" not in rd:
                    rd["long_factor"] = list(rd["short_factor"])

        super().__init__(**kwargs)
        raw_top_k = core_values.pop("top_k", None)
        for name, value in core_values.items():
            setattr(self, name, value)
        if not hasattr(self, "moe_top_k"):
            self.moe_top_k = int(raw_top_k if raw_top_k is not None else 34)
        for rkey in ("rope_scaling", "rope_parameters"):
            rd = getattr(self, rkey, None)
            if isinstance(rd, dict) and str(rd.get("rope_type", "")).lower() == "longrope":
                if "short_factor" in rd and "long_factor" not in rd:
                    rd["long_factor"] = list(rd["short_factor"])
        self.ignore_keys_at_rope_validation = ["mscale", "rotary_dim"]  # list: JSON-serializable (set broke repr/export)

        # Mirror standard HuggingFace / Ergo-style attributes
        self.hidden_size = self.hidden_dim
        self.intermediate_size = self.ffn_dim
        self.shared_intermediate_size = self.ffn_dim
        self.num_hidden_layers = self.n_layer
        self.num_attention_heads = self.n_head
        self.num_key_value_heads = (
            self.num_key_value_heads if self.num_key_value_heads is not None else self.n_head
        )
        self.max_position_embeddings = self.max_seq_len
        self.rope_theta = self.rope_base
        self.moe_routing_method = self.router_mode
        self.moe_expert_rank = self.expert_rank
        self.moe_swarm_rank = self.swarm_rank
        self.moe_lora_alpha = self.lora_alpha

    def to_core_config(self):
        """Convert to the native dataclass consumed by QuillanRoninOni."""
        try:
            from .quillan_v5_4_oni import QuillanOniConfig as CoreConfig
        except ImportError:
            from quillan_v5_4_oni import QuillanOniConfig as CoreConfig

        values = {
            field.name: (getattr(self, "moe_top_k", 34) if field.name == "top_k" else getattr(self, field.name))
            for field in fields(CoreConfig)
        }
        return CoreConfig(**values)

    @classmethod
    def mini_24l(cls, **kwargs):
        """Quillan-Ronin Mini 24L GQA (~0.58B, 896/4864/L24/14Q/2KV)."""
        try:
            from .oni_v2_config import owner_config
        except ImportError:
            from oni_v2_config import owner_config

        core = owner_config("mini")
        defaults = {field.name: getattr(core, field.name) for field in fields(core)}
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def flagship_16l(cls, **kwargs):
        """Quillan-Ronin Flagship 16L GQA (~1.36B, 2048/8192/L16/32Q/8KV)."""
        try:
            from .oni_v2_config import owner_config
        except ImportError:
            from oni_v2_config import owner_config

        core = owner_config("main")
        defaults = {field.name: getattr(core, field.name) for field in fields(core)}
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def mini_6l(cls, **kwargs):
        """Legacy preset alias mapped to owner Full-Depth Mini 24L GQA."""
        return cls.mini_24l(**kwargs)

    @classmethod
    def main_12l(cls, **kwargs):
        """Legacy preset alias mapped to owner Full-Depth Flagship 16L GQA."""
        return cls.flagship_16l(**kwargs)
