"""Phase 1 explicit module registry (JD decisions 2026-12-16).

Every module oni.py imports is declared here with a lane. A designed-in
module that cannot import FAILS LOUD (QuillanImportError) instead of
silently becoming None. Lanes: model / runtime / harness / deleted.
Dense-pull all 34, no token skipping, scale-in hard limits.
"""
import importlib
import os


class QuillanImportError(ImportError):
    pass


# module -> lane. Canonical filenames live beside this file in src/;
# originals on JD disk carry upload suffixes (see ../inventory.json).
MODULE_LANES = {
    "oni_paths": "runtime", "quillan_ternary": "model", "quillan_dense_pull": "model", "quillan_recurrence": "model", "quillan_eggroll": "model", "quillan_continual": "harness",  # Phase 2/3/4/5/6 canonical
    "evo_moe": "model", "mamba_block": "deleted",  # fake+leaky; quarantined Phase 1
    "flash_attn_wrapper": "runtime", "swarm_real": "runtime",
    "world_model_oni": "model", "speculative_decode": "runtime",
    "nitro_pocket": "runtime", "es_at_scale": "model",
    "protrian_memo": "runtime", "moba_attention": "runtime",
    "speculative_sampling": "runtime", "quillan_tristack_loop": "model",
    "ecdysis_harness": "harness",
    "quillan_gap_declarations": "harness", "quillan_gates": "harness",  # gap-closure 2026-12-16
    "quillan_bitlinear_migration": "model", "quillan_lm_head": "model",
    "quillan_qlon_export": "runtime",
    # Wave 0 (2026-12-23): oni imports added since Phase 1, declared so
    # registry_covers_oni_imports passes on evidence, not exemption.
    "quillan_handwritten_gate": "model", "quillan_handwritten_format": "model",
    "quillan_handwritten_council": "model", "quillan_handwritten_prism": "model",
    "quillan_handwritten_identity": "model",
    "quillan_handwritten_oscillator": "model",
    "quillan_handwritten_deliberation": "model",
    "quillan_lane_a_attention_recurrence": "model",
    "quillan_p1_losses": "model",  # quillan_paper_wiring deleted Dec23 next-step
    "direct_dec23_attention_recurrence": "model",
    "direct_dec23_moe_loss": "model", "quillan_paper133_formulas": "model",
    "quillan_seed_papers": "model", "quillan_p1_quant": "model",
    "quillan_system_prompt": "harness", "quillan_p1_harness": "harness",
    # Integration2 Dec23: batch B/C direct modules, always-on.
    "direct_dec23b_losses_attention": "model",
    "direct_dec23b_moe_engine_optimizer": "model",
    "direct_dec23c_engine_moe": "model",
}
for _m in [
    "paper_01_profiler", "paper_02_abductive", "paper_03_proxy_kd",
    "paper_04_memo", "paper_05_07_heterogeneous", "paper_08_10_inference_pack",
    "paper_11_15_quant_memory_pack", "paper_16_20_agent_evolution_pack",
    "paper_21_25_grt_coordination_pack", "paper_26_30_recurrent_diffusion_pack",
    "paper_31_35_testtime_world_pack", "paper_36_40_bitnet_optimizer_pack",
    "paper_41_45_moe_rl_pack", "paper_46_50_mamba_moe_pack",
    "paper_51_flash3_pack", "paper_56_60_scale_pack",
    "paper_61_65_efficient_moe_pack", "paper_66_70_ste_pack",
    "paper_71_75_moe_edge_pack", "paper_76_80_mor_pack",
    "paper_81_85_forgetting_anomaly_pack", "paper_86_90_persistent_prompt_ccrl_pack",
    "paper_91_95_swarm_prover_bitnetcpu_pack", "paper_96_100_edge_dali_dgpo_dream_pack",
    "paper_101_105_consciousness_prophet_modse_pack",
    "paper_106_110_predatory_sovereign_pack", "paper_111_115_reactive_wikiskill_pack",
    "paper_116_120_codex_virality_proof_pack", "paper_121_standalone_tools_pack",
    "paper_122_bitnet_family_pack", "paper_123_heterogeneous_offload_pack",
]:
    # Lane "model" here means only "imported by the model tree"; packs mix
    # model + harness papers, so lane is NOT paper model coverage. Paper
    # coverage class is paper_coverage_class() below (section E relabel).
    MODULE_LANES.setdefault(_m, "model")
for _m in ["ai_consciousness_evaluator","ax_prover_engine","beyond_158_bits","bitnet_2b4t_engine","bitnet_a48","bitnet_b158_engine","bitnet_cpp_edge","bitnet_cpu_infra","bitnet_scaling_engine","bitnet_v2_engine","dali_moe_engine","deep_optimizer_states","dflash_engine","es_at_scale_engine","hybrid_runtime","inverse_cryptography_engine","quillan_v10_unrolled_sovereign","sol_pi_harness"]:
    MODULE_LANES.setdefault(_m, "model")  # transitive pack deps, inventoried Phase 1

# --- Honesty relabel (plan 2026-12-18 section E + phase 0) -----------------
# Canonical paper-ID classification. Pure data, no imports: this module is
# imported early by oni, so the sets live here (single source, no drift) (single source, no drift). Harness/governance/data papers
# are real work but NEVER model coverage; registry/hook counts are not
# integration -- only named call sites that actually execute count.
# Reconciliation: 162 docs = 137 non-duplicates + 25 duplicates;
# 137 = 78 model-slot + 59 harness (section E);
# 78 = 76 model-coverage-eligible + 2 declared-none (127, 154).
HARNESS_IDS = frozenset({  # plan section E, exactly 59
    1, 2, 18, 19, 20, 21, 23, 24, 25, 28, 30, 39, 41, 42, 45, 46, 47,
    51, 52, 54, 55, 56, 58, 66, 67, 68, 72, 79, 80, 86, 90, 91, 93, 94,
    108, 109, 119, 121, 123, 124, 128, 129, 131, 134, 135, 136, 137, 138,
    139, 140, 141, 143, 144, 148, 151, 155, 156, 158, 159,
})
# Declared-none: no mechanism in source, zero coverage, never upgraded.
# 14 sit inside section E; 127/154 sit in model groups (B/D) and are the
# reason model-slot (78) != model-coverage-eligible (76).
# Wave 0 (2026-12-23): +6 invented-stub deletions 67/119/128/131/136/156
# (textbook/transcript/announcement/image-only rows; impl + hook + flag
# physically deleted, declarations in remaining_lane2/3 DECLARED_NONE).
# Dec23 integration: +159 WikiSkill declared-none (no skill store in
# model forward; consolidation is a harness lane, dead branch deleted).
# Dec23 module-only lane: +161 Seed1.5-VL declared-none (no vision
# tower / image input in text-only model; evidence in moduleonly
# report). Model-coverage-eligible 76 -> 75.
NONE_IDS = frozenset({45, 52, 67, 80, 91, 108, 119, 121, 127, 128, 131,
                      136, 148, 151, 154, 156, 159, 161})
# Section-E rows whose plan insertion is NONE (honest-label/docs/math-lane/
# quarantine): subset of HARNESS_IDS, zero model coverage like the rest.
HONEST_LABEL_NONE_IDS = frozenset({
    45, 47, 52, 55, 66, 67, 68, 72, 80, 86, 90, 91, 108, 119, 121, 123,
    128, 131, 134, 135, 136, 139, 140, 148, 151, 156, 158,
})
DUPLICATE_IDS = frozenset({  # canonical ID implements once, excluded
    5, 6, 10, 16, 29, 33, 34, 48, 50, 59, 64, 81, 87, 88, 96, 98, 112,
    113, 114, 115, 125, 130, 147, 152, 153,
})
# Invented stubs inside section E (plan phase 0): derived/invented modules
# with no mechanism in the source paper. Wave 0 (2026-12-23): physically
# DELETED (impl classes, hook factories, flags) and moved to NONE_IDS /
# declared-no-mechanism. Set kept as the deletion record; none of these
# IDs may re-enter a hook registry without a real mechanism + JD approval.
INVENTED_STUB_IDS = frozenset({67, 119, 128, 131, 136, 156})
_ALL_PAPER_IDS = frozenset(range(1, 163))
MODEL_SLOT_IDS = _ALL_PAPER_IDS - DUPLICATE_IDS - HARNESS_IDS      # 78
MODEL_COVERAGE_IDS = MODEL_SLOT_IDS - NONE_IDS                      # 76
assert len(HARNESS_IDS) == 59 and len(NONE_IDS) == 18
assert len(DUPLICATE_IDS) == 25 and len(MODEL_SLOT_IDS) == 78
assert len(MODEL_COVERAGE_IDS) == 75  # Dec23 module-only: -161 declared-none
assert HONEST_LABEL_NONE_IDS < HARNESS_IDS
assert INVENTED_STUB_IDS < HARNESS_IDS and INVENTED_STUB_IDS <= NONE_IDS
assert not (MODEL_COVERAGE_IDS & (HARNESS_IDS | NONE_IDS | DUPLICATE_IDS))


def paper_coverage_class(paper_id) -> str:
    """'model' | 'harness' | 'declared-none' | 'duplicate' | 'unknown'.

    Declared-none wins over harness/model-slot so 127/154 (model groups)
    and the 8 section-E declared-none all report zero-coverage class.
    Harness IDs that are also honest-label-none still classify 'harness'
    unless declared-none; check HONEST_LABEL_NONE_IDS for that subset.
    """
    try:
        pid = int(paper_id)
    except (TypeError, ValueError):
        return "unknown"
    if pid in NONE_IDS:
        return "declared-none"
    if pid in HARNESS_IDS:
        return "harness"
    if pid in DUPLICATE_IDS:
        return "duplicate"
    if pid in MODEL_COVERAGE_IDS:
        return "model"
    return "unknown"


IMPORT_FAILURES = {}


def strict_imports() -> bool:
    """Fail-loud is default. QUILLAN_STRICT_IMPORTS=0 is an explicit,
    logged escape hatch for archaeology only -- never for shipped runs."""
    return os.environ.get("QUILLAN_STRICT_IMPORTS", "1") != "0"


def record_failure(module: str, exc: BaseException) -> None:
    IMPORT_FAILURES[module] = f"{type(exc).__name__}: {exc}"
    if strict_imports():
        raise QuillanImportError(
            f"designed-in module {module!r} (lane={MODULE_LANES.get(module,'undeclared')}) "
            f"failed to import: {exc}. Silent-None is banned (Phase 1). "
            f"Fix the module, or declare it deleted in quillan_registry."
        ) from exc


def require(module: str, *symbols: str):
    """Import module + symbols or raise QuillanImportError."""
    try:
        mod = importlib.import_module(module)
        return tuple(getattr(mod, s) for s in symbols) if len(symbols) != 1 else getattr(mod, symbols[0])
    except Exception as exc:  # noqa: BLE001 - re-raised loud
        record_failure(module, exc)
        return (None,) * len(symbols) if len(symbols) != 1 else None
