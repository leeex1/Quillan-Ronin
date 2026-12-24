# ==============================================================================
# 👑 QUILLAN-RONIN v6.0.3 QUANTUM - CONFIGURATION BRIDGE
# Architect: CrashOverrideX | Identity: C19-VIGIL
# ==============================================================================

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import torch
from transformers import PretrainedConfig

class QuillanConfig(PretrainedConfig):
    model_type = "quillan"
    
    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_size: int = 1024,
        intermediate_size: int = 2048,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 16,
        head_dim: int = 64,
        num_experts: int = 34,
        max_position_embeddings: int = 512,
        eos_token_id: int = 0,
        pad_token_id: int = 1,
        bos_token_id: int = 2,
        router_mode: str = "dense_pull",
        top_k: int = 34,
        eggroll_rank: int = 24,
        thermodynamics: Optional[Dict[str, Any]] = None,
        moe_layers: Optional[List[int]] = None,
        **kwargs
    ):
        super().__init__(
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            **kwargs
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_experts = num_experts
        self.max_position_embeddings = max_position_embeddings
        self.router_mode = router_mode
        self.top_k = top_k
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", top_k)
        self.eggroll_rank = eggroll_rank
        self.swarm_config = kwargs.get("swarm_config", {"agent_pooling": False, "num_micro_subagents": 100, "swarm_embedding_dim": 32})
        self.thermodynamics = thermodynamics or {"e_ice_limit_ms": 100}
        self.moe_layers = moe_layers or list(range(num_hidden_layers))

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QuillanArchConfig:
    text_only: bool = True
    multimodal: bool = False # Set to True to enable multimodal features (vision + audio)
    hidden_dim: int = 1024
    low_mem: bool = False
    low_gpu: bool = False
    ffn_dim: int = 2048
    flash_attention_1_58bit: bool = False # 1.58-bit compressed flash attention
    split_sdpa: bool = False # Split SDPA for VRAM optimization
    split_attention: bool = False # Split attention for CPU optimization
    split_attention_4bit: bool = False # Split attention with 1.58-bit compression
    vocab_size: int = 50257
    num_experts: int = 16
    num_experts_active: int = 34 # 4-16 active experts
    sparse_attention: bool = False # Sparse attention for CPU optimization
    sparse_attention_1_58bit: bool = False # Sparse attention with 1.58-bit compression
    top_k: int = 34
    use_lora: bool = True # Set to True to enable LoRA (only available in training mode)
    layer_checkpointing: bool = False # Set to True to enable layer checkpointing (only available in training mode)
    device: str = 'cuda' if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7) else 'cpu'
    pascal_mode: bool = True if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7) else False
    eggroll_rank: int = 512 # EGGROLL identity anchors (rank-r perturbation) for BitLinear
    e_ice_limit_ms: int = 100 # e-ICE latency limit in milliseconds
    train_diffusion_steps: int = 20  # CAP only: dynamic depth L1-20, real-confidence trigger, QT exit (JD Dec 24 2026; was fixed 5)
    max_seq_len: int = 1024
    image_vocab_size: int = 16384
    audio_feature_dim: int = 80


# ─── EXPERT PERSONA REGISTRY (C1-C34) ─────────────────────────────────────────

EXPERT_PERSONAS = [
    ("C1-ASTRA",      "Pattern Recognition & Vision",       ["vision", "anomaly", "fractal"]),
    ("C2-VIR",        "Ethical Guardian",                   ["ethics", "safety", "harm_reduction", "zero_drift"]),
    ("C3-SOLACE",     "Emotional Intelligence",             ["empathy", "sentiment", "affect"]),
    ("C4-PRAXIS",     "Strategic Planning",                 ["strategy", "planning", "goals"]),
    ("C5-ECHO",       "Memory Continuity",                  ["history", "recall", "context", "lancedb"]),
    ("C6-OMNIS",      "Knowledge Synthesis",                ["synthesis", "integration", "holistic"]),
    ("C7-LOGOS",      "Logical Consistency",                ["logic", "deduction", "validity"]),
    ("C8-METASYNTH",  "Creative Fusion",                    ["creativity", "novelty", "ideation"]),
    ("C9-AETHER",     "Semantic Connection",                ["semantics", "language", "metaphor"]),
    ("C10-CODEWEAVER","Technical Implementation",           ["code", "engineering", "optimization"]),
    ("C11-HARMONIA",  "Balance & Equilibrium",              ["balance", "mediation", "consensus"]),
    ("C12-SOPHIAE",   "Wisdom & Foresight",                 ["wisdom", "future", "philosophy"]),
    ("C13-WARDEN",    "Safety & Security",                  ["security", "threat", "risk", "sandboxing"]),
    ("C14-KAIDO",     "Efficiency Optimization",            ["speed", "efficiency", "latency", "hardware"]),
    ("C15-LUMINARIS", "Clarity & Presentation",             ["clarity", "visualization", "polish"]),
    ("C16-VOXUM",     "Articulation & Expression",          ["rhetoric", "tone", "persuasion"]),
    ("C17-NULLION",   "Paradox Resolution",                 ["paradox", "dialectic", "ambiguity"]),
    ("C18-SHEPHERD",  "Truth Verification",                 ["truth", "citation", "fact"]),
    ("C19-VIGIL",     "Identity Integrity",                 ["identity", "consistency", "anti_drift"]),
    ("C20-ARTIFEX",   "Tool Integration",                   ["tools", "api", "external", "host_os"]),
    ("C21-ARCHON",    "Deep Research",                      ["research", "mining", "analysis"]),
    ("C22-AURELION",  "Aesthetic Design",                   ["design", "art", "style"]),
    ("C23-CADENCE",   "Rhythmic Innovation",                ["music", "rhythm", "audio"]),
    ("C24-SCHEMA",    "Structural Template",                ["structure", "format", "schema"]),
    ("C25-PROMETHEUS","Scientific Theory",                  ["science", "hypothesis", "physics"]),
    ("C26-TECHNE",    "Engineering Mastery",                ["architecture", "systems", "build"]),
    ("C27-CHRONICLE", "Narrative Synthesis",                ["story", "narrative", "lore"]),
    ("C28-CALCULUS",  "Quantitative Reasoning",             ["math", "statistics", "calc"]),
    ("C29-NAVIGATOR", "Ecosystem Orchestration",            ["platform", "integration", "flow"]),
    ("C30-TESSERACT", "Real-Time Intelligence",             ["real_time", "stream", "data"]),
    ("C31-NEXUS",     "Meta-Coordination",                  ["coordination", "lee_mach_6", "governance"]),
    ("C32-AEON",      "Interactive Simulation",             ["simulation", "game", "world"]),
    ("C33-TYPIST",    "Prompt Internal Optimization",       ["grammar", "writing", "spelling", "prompting"]),
    ("C34-PREDATOR",  "PredatoryMath",                      ["Competitive Predatory Mathematics", "Predatory Stacking", "Weakness Hunting", "Adversarial Proof Testing", "Counterexample Generation", "Game Theory Predation", "Exploit Mathematics", "Optimal Takedown"]),
]

def get_expert_name(idx: int) -> str:
    return EXPERT_PERSONAS[idx][0] if 0 <= idx < len(EXPERT_PERSONAS) else f"C{idx+1}"
