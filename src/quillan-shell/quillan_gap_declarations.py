"""Declared gaps / degradations registry (Task 1c, 2026-12-16).

Single structured place where every known not-implemented, deferred,
deleted-sidecar, checkpoint-missing, or declared-degraded item is named
with module, reason, severity, and handling. Nothing here is a quality
claim; entries exist so absence is never silent.

Rules enforced by callers:
- Enabling a config flag whose entry status is in REFUSED_STATUSES must
  raise (oni ``QuillanOniConfig.__post_init__`` inline, names cross-checked
  against this registry by tests; ``quillan_gates.gap_gate`` for dicts).
- Checkpoint keys matching an entry's ``checkpoint_prefixes`` have the
  declared handling (drop / train-from-scratch / migrate); any other
  missing/unexpected key is undeclared and fails the round-trip gate.
- Forward-path sidecar exceptions in oni are recorded at runtime on
  ``model._declared_degradations`` (site, error type, message) instead of
  being swallowed; ``QUILLAN_STRICT_FORWARD=1`` makes them fail loud.
- ``_fired`` telemetry only records sites that executed compute in that
  pass. No-compute / duplicate-family sites go to
  ``model._declared_not_fired`` (see FAKE_FIRED_SITES below).

JD binding context: dense-pull all 34 every token, no token skipping,
scale-in, strict ternary, full architecture every step. Deferred items
below must not be reintroduced as sparse/token-skipping sidecars.
"""
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

REFUSED_STATUSES = ("deferred_unimplemented", "deleted_refused")


@dataclass(frozen=True)
class GapDeclaration:
    name: str
    module: str
    kind: str  # deferred | checkpoint_missing | deleted_sidecar |
    #            forward_except_class | import_except_class | fake_fired_site
    status: str  # deferred_unimplemented | deleted_refused |
    #              implemented_rebuild_deferred | declared_degraded |
    #              declared_drop | train_from_scratch_declared |
    #              migrate_declared | fail_loud | legitimate_fallback
    severity: str  # low | medium | high
    reason: str
    handling: str
    config_flag: Optional[str] = None
    checkpoint_prefixes: Tuple[str, ...] = ()


DECLARED_DEGRADATIONS: Tuple[GapDeclaration, ...] = (
    # ---- Deferred items (Phase 3 report, exact names) ----
    GapDeclaration(
        name="abductive_jump_rebuild",
        module="paper_02_abductive.AbductiveJump",
        kind="deferred",
        status="deferred_unimplemented",
        severity="medium",
        reason="Phase 3 deferred the abductive-jump rebuild as a small gated "
               "sub-item. The legacy paper_02 AbductiveJump IS implemented and "
               "wired (use_abductive, aux loss + deliberation hook); only the "
               "rebuild is unimplemented.",
        handling="use_abductive keeps the legacy implementation. Enabling "
                 "use_abductive_jump_rebuild raises until the rebuild lands "
                 "with its own CE probe.",
        config_flag="use_abductive_jump_rebuild",
    ),
    GapDeclaration(
        name="diverse_moe",
        module="quillan_v5_4_oni.QuillanRoninOni.diverse_moe",
        kind="deleted_sidecar",
        status="deleted_refused",
        severity="medium",
        reason="Phase 3 deleted the DiverseSizeMoE sidecar; its MoDSE math was "
               "harvested into council rank pairs (expert_rank_mode=modse_pairs, "
               "sum-rank neutral). A diverse-size sidecar blend would break "
               "scale-in / dense-pull accounting.",
        handling="use_diverse_moe=True raises in config. diverse_moe is None. "
                 "Legacy checkpoint keys under diverse_moe. are dropped, declared.",
        config_flag="use_diverse_moe",
        checkpoint_prefixes=("diverse_moe.",),
    ),
    GapDeclaration(
        name="shared_segmented_moe",
        module="quillan_v5_4_oni.UnrolledCouncilMoEBlock.deepseek_shared_*",
        kind="implemented_direct",
        status="implemented_always_on",
        severity="low",
        reason="[75] DeepSeekMoE dense form implemented Dec23 module-only "
               "lane: shared segmented expert (2 segments, coefficient 1, "
               "ungated) width carved exact-equal from dense FFN budget "
               "(3HF exact, bias delta -2S/block declared); routed = 34 "
               "council experts under dense pull. Checkpoint geometry "
               "changes (c_fc/c_proj shrink, deepseek_shared.* new).",
        handling="Always-on, no flag (use_shared_segmented_moe deleted). "
                 "Old sidecar blend is not the mechanism and is not claimed.",
        config_flag="",
    ),
    GapDeclaration(
        name="mohge_cluster_pull",
        module="quillan_v5_4_oni.cluster_factorized_pull",
        kind="implemented_direct",
        status="implemented_flag_off_identity",
        severity="low",
        reason="[104] cluster-factorized dense pull implemented Dec 18 2026 in "
               "PersonaPullGate.forward: alpha_e=alpha_cluster*alpha_within, "
               "all 34 every token, exact flat-softmax identity at taus=1. "
               "Adoption (non-1 taus) still requires JD-approved GPU A/B CE probe.",
        handling="use_mohge_cluster_pull enables the factorization; default off. "
                 "Rank telemetry remains labelled telemetry, not coverage.",
        config_flag="use_mohge_cluster_pull",
    ),
    GapDeclaration(
        name="evo_moe_anti_homogeneity_spawn",
        module="quillan_v5_4_oni.UnrolledCouncilMoEBlock.evo_spawn_init",
        kind="implemented_direct",
        status="implemented_flag_off_identity",
        severity="low",
        reason="[85] spawn init implemented Dec 18 2026: pair child<="
               "beta*parent+(1-beta)*child_pre over same-shape params, "
               "param-neutral, beta=0 exact identity, cosine stats returned. "
               "Adoption (beta>0) requires JD-approved A/B + collapse diagnostics.",
        handling="use_evo_moe_anti_homogeneity_spawn runs spawn at construction "
                 "with evo_spawn_beta (default 0 identity); default off.",
        config_flag="use_evo_moe_anti_homogeneity_spawn",
    ),
    # ---- Checkpoint missing / unexpected modules (never silent) ----
    GapDeclaration(
        name="abductive_jump",
        module="paper_02_abductive.AbductiveJump",
        kind="checkpoint_missing",
        status="train_from_scratch_declared",
        severity="medium",
        reason="abductive_jump is instantiated only when use_abductive and "
               "paper_02 wired; older/other-config checkpoints may lack its "
               "keys, and construction failure sets it to None.",
        handling="Missing keys with use_abductive=True = train-from-scratch "
                 "declared (random init, must be reported in the migration "
                 "log, never silent). With use_abductive=False the module is "
                 "None and legacy keys are unexpected-declared-drop. "
                 "Construction failure is recorded in _declared_degradations.",
        config_flag="use_abductive",
        checkpoint_prefixes=("abductive_jump.",),
    ),
    GapDeclaration(
        name="grt_core",
        module="quillan_tristack_loop.TristackLoop.grt_core / legacy GRT gate",
        kind="checkpoint_missing",
        status="migrate_declared",
        severity="high",
        reason="Two grt_core meanings: (1) legacy GRT gate_A/gate_B/iter_embed, "
               "replaced Phase 4 by recurrence.gate_in/gate_out/bias/iter_embed "
               "(param-equal, bias polarity +2.5 -> +4 reset); (2) "
               "tristack.grt_core small FFN, zero-init final layer = identity.",
        handling="Legacy gate keys migrate via the Phase 4 converter "
                 "(gate_A->gate_in, gate_B->gate_out, bias reset, iter_embed "
                 "same), measured before claiming parity. Missing "
                 "tristack.grt_core keys = train-from-scratch declared "
                 "(zero-init identity at load). Unconverted legacy keys left "
                 "in a checkpoint are unexpected and fail the gate.",
        checkpoint_prefixes=("tristack.grt_core.", "grt_core."),
    ),
    GapDeclaration(
        name="mixture_of_recursions",
        module="quillan_v5_4_oni.QuillanRoninOni.mixture_of_recursions",
        kind="deleted_sidecar",
        status="deleted_refused",
        severity="medium",
        reason="Phase 4 deleted the MoR sidecar; its Middle-Cycle layout lives "
               "in fixed-R recurrence over real blocks. Per-token recursion "
               "depth is token skipping and banned.",
        handling="use_mor=True raises in config. mixture_of_recursions is "
                 "None. Legacy checkpoint keys are dropped, declared.",
        config_flag="use_mor",
        checkpoint_prefixes=("mixture_of_recursions.",),
    ),
    GapDeclaration(
        name="mod_routers",
        module="quillan_v5_4_oni.QuillanRoninOni.mod_routers",
        kind="deleted_sidecar",
        status="deleted_refused",
        severity="medium",
        reason="MoD per-layer token routers only exist under use_mod, which "
               "config refuses (token skipping banned, JD decision 2). "
               "mod_routers is therefore always None in shipped configs.",
        handling="use_mod=True raises in config. Legacy checkpoint keys under "
                 "mod_routers. are dropped, declared.",
        config_flag="use_mod",
        checkpoint_prefixes=("mod_routers.",),
    ),
    GapDeclaration(
        name="ste_pack_dfa_B",
        module="paper_66_70_ste_pack.STEPack.dfa.B",
        kind="checkpoint_missing",
        status="declared_drop",
        severity="low",
        reason="Phase 1: ste_pack.dfa.B was a dead 200005xhidden buffer "
               "(~819MB fp32 at Mini scale), never consumed. Now seeded and "
               "persistent=False, regenerable, absent from state_dict. It is "
               "NOT random-init-on-load; absence is the designed state.",
        handling="Old checkpoints containing ste_pack.dfa.B: drop that key on "
                 "migration, reported. New checkpoints must not contain it; "
                 "its absence is never a missing-key failure.",
        checkpoint_prefixes=("ste_pack.dfa.B",),
    ),
    # ---- Except-handler classes (inventory 2026-12-16, oni 7893 lines) ----
    GapDeclaration(
        name="import_time_excepts",
        module="quillan_v5_4_oni (module head)",
        kind="import_except_class",
        status="fail_loud",
        severity="high",
        reason="36 module-level handlers (33 ImportError + 3 tuple forms). "
               "Phase 1 already made them fail-loud: each calls "
               "record_import_failure, which raises unless "
               "QUILLAN_STRICT_IMPORTS=0 (archaeology escape only). Sole "
               "exempt handler is oni_paths path resolution with a defined "
               "fallback directory.",
        handling="No change in Task 1c; declared here so the class is "
                 "accounted for. Strict import test proves 0 degraded packs.",
    ),
    GapDeclaration(
        name="forward_sidecar_excepts",
        module="quillan_v5_4_oni.QuillanRoninOni.forward",
        kind="forward_except_class",
        status="declared_degraded",
        severity="medium",
        reason="52 except-Exception handlers in forward wrap optional paper "
               "sidecars / telemetry / aux blends. The dense-pull council "
               "core, recurrence, and lm_head are NOT inside these handlers. "
               "Previously they swallowed silently (pass / _last_*=None).",
        handling="Task 1c: every handler records (site, error type, message) "
                 "on model._declared_degradations before its original body "
                 "runs; original fallback body unchanged. "
                 "QUILLAN_STRICT_FORWARD=1 re-raises as RuntimeError "
                 "(fail-loud mode for probes).",
    ),
    GapDeclaration(
        name="aux_losses_excepts",
        module="quillan_v5_4_oni.QuillanRoninOni._aux_losses",
        kind="forward_except_class",
        status="declared_degraded",
        severity="medium",
        reason="27 handlers in _aux_losses (26 Exception + 1 "
               "AttributeError/KeyError/RuntimeError) wrap optional aux-loss "
               "terms. A swallowed aux term silently changes the training "
               "loss composition, so silence was the bug.",
        handling="Same recording + strict-env fail-loud as forward. Aux dict "
                 "keys present/absent per pass are the honest record of "
                 "which terms actually contributed.",
    ),
    GapDeclaration(
        name="block_forward_excepts",
        module="UnrolledCouncilMoEBlock.forward / CausalSelfAttention.forward",
        kind="forward_except_class",
        status="declared_degraded",
        severity="low",
        reason="3 except-Exception handlers: 2 AQCS telemetry stashes in the "
               "MoE block, 1 TieredKV side-record in attention. Neither "
               "touches the residual stream. The 2 TypeError handlers in the "
               "MoE block are legitimate signature fallbacks (expert called "
               "with/without gov_scale) and are declared separately.",
        handling="Recorded on the block's _declared_degradations; strict-env "
                 "fail-loud applies. TypeError fallbacks unchanged.",
    ),
    GapDeclaration(
        name="expert_signature_typeerror_fallback",
        module="UnrolledCouncilMoEBlock.forward",
        kind="forward_except_class",
        status="legitimate_fallback",
        severity="low",
        reason="2 except-TypeError handlers retry experts[e](inp) when "
               "experts[e](inp, gov_scale) raises TypeError. This is an "
               "interface-compat retry, not a swallow: the expert still runs "
               "for every token (dense-pull preserved).",
        handling="Left as-is, declared. A TypeError raised inside an expert "
                 "body would also trigger the retry and then surface from "
                 "the second call -- not silent.",
    ),
    GapDeclaration(
        name="init_construction_excepts",
        module="QuillanRoninOni.__init__ / CausalSelfAttention.__init__",
        kind="forward_except_class",
        status="declared_degraded",
        severity="medium",
        reason="5 construction handlers (abductive_jump, distill_head, "
               "hetero_manager, edge_kernel_picker, moba) set the module to "
               "None on failure. Config asked for the module; silently "
               "getting None changes the architecture.",
        handling="Task 1c: recorded on _declared_degradations (created before "
                 "these constructions run); strict-env fail-loud applies. "
                 "Checkpoint handling for abductive_jump declared above.",
    ),
    GapDeclaration(
        name="generate_deliberate_excepts",
        module="QuillanRoninOni.generate/_generate_legacy/deliberate/format_output",
        kind="forward_except_class",
        status="declared_degraded",
        severity="low",
        reason="5 handlers outside forward: generate falls back to "
               "_generate_legacy on Exception (behavior change, was silent); "
               "deliberate/format_output/_generate_legacy pass-or-fallback "
               "handlers.",
        handling="Recorded on _declared_degradations; strict-env fail-loud "
                 "applies, so the legacy-generate fallback is never silent.",
    ),
    GapDeclaration(
        name="sandbox_and_pack_excepts",
        module="HardenedSandbox.run / PackedTernaryLinear.pack_from_float / "
               "BatchedCouncilCompute._check",
        kind="forward_except_class",
        status="legitimate_fallback",
        severity="low",
        reason="Sandbox handlers return structured error dicts to the caller "
               "(not a swallow). pack_from_float handlers fall back to "
               "no-Hadamard packing. _check returns False = use loop path. "
               "None of these are forward-path silent degradations.",
        handling="Left as-is, declared here for inventory completeness.",
    ),
    # ---- _fired honesty ----
    GapDeclaration(
        name="fake_fired_sites",
        module="quillan_v5_4_oni.QuillanRoninOni.forward",
        kind="fake_fired_site",
        status="declared_degraded",
        severity="medium",
        reason="114 _fired.append sites inventoried; the sites in "
               "FAKE_FIRED_SITES appended telemetry with no compute executed "
               "at that site in the pass (duplicate-family markers, "
               "architecture-name markers, or mechanisms that live elsewhere "
               "in the graph, e.g. ST-MoE z-loss in _aux_losses, STE in "
               "ternary quantizers). Reporting them as fired was dishonest.",
        handling="Task 1c: those sites append to model._declared_not_fired "
                 "with status declared_not_fired and the original payload; "
                 "_fired now only contains sites that executed compute in "
                 "the pass. get_paper_wiring_registry reports both lists.",
    ),
    GapDeclaration(
        name="deliberation_diffusion_eval_nondeterminism",
        module="quillan_v5_4_oni.ModalityIsolatedThermoDiffusion._step",
        kind="deferred",
        status="declared_degraded",
        severity="high",
        reason="Phase 4 flag: deliberation diffusion was nondeterministic in "
               "eval (~0.01 logit self-diff). Cause: Langevin randn in "
               "_step ran unconditionally, and deliberation only calls the "
               "diffusion in eval (not self.training).",
        handling="Task 1c fix: Langevin noise only when self.training; eval "
                 "deliberation is deterministic (temperature-0 path). "
                 "Training the diffusion module directly keeps stochasticity. "
                 "Proven by tests/test_gap_forward_triage.py (tiny).",
    ),
)

# _fired sites with no compute at the site -> declared_not_fired (Task 1c).
# Names verified against forward source 2026-12-16: each append was
# unconditional (or config-flag-only) with a constant payload.
FAKE_FIRED_SITES: Tuple[str, ...] = (
    "dflash_speculative", "flash_attention_2", "flash_attention_v1_io_aware",
    "mixtral_of_experts", "mixtral_v2", "outrageously_large_moe",
    "pattern_to_partner", "distillation_system_prompt_audit",
    "predatory_stacking_core", "predatory_stacking_dup",
    "breaking_ramsey_tower", "ramsey_ala_dup",
    "quillan_the_agi", "path_to_true_agi", "advanced_cognitive_engine_dup",
    "quillan_agi_architecture", "path_to_true_agi_dup",
    "architecture_audit_deep_dive", "v4_2_wrapper_shim",
    "reactive_consciousness", "reactive_agi_dup",
    "reactive_consciousness_dup", "sovereign_cognition_hnmoe",
    "sovereign_cognition_dup", "sparsely_gated_moe", "st_moe_stable",
    "st_moe_transferable_dup", "bengio_ste_estimator",
    "switch_transformer_scaling", "six_point_four_million_anomaly_dup",
    "six_point_four_million_anomaly", "quillan_codex_dup",
    "virality_paradox_dup", "understanding_ste_analysis",
    "zero_infinity_memory", "wikiskill_declared_none",  # Dec23 159 declared-none; step_profiler deleted (runner gate)
)

REQUIRED_DECLARATIONS: Tuple[str, ...] = (
    "abductive_jump_rebuild", "diverse_moe", "shared_segmented_moe",
    "mohge_cluster_pull", "evo_moe_anti_homogeneity_spawn",
    "abductive_jump", "grt_core", "mixture_of_recursions", "mod_routers",
    "ste_pack_dfa_B", "import_time_excepts", "forward_sidecar_excepts",
    "aux_losses_excepts", "fake_fired_sites",
    "deliberation_diffusion_eval_nondeterminism",
)

_BY_NAME = {d.name: d for d in DECLARED_DEGRADATIONS}


def declarations() -> List[Dict[str, Any]]:
    """All declarations as plain dicts (JSON-serializable)."""
    return [asdict(d) for d in DECLARED_DEGRADATIONS]


def get(name: str) -> Optional[GapDeclaration]:
    return _BY_NAME.get(name)


def _config_value(config: Any, flag: str) -> Any:
    if isinstance(config, dict):
        return config.get(flag, False)
    return getattr(config, flag, False)


def unimplemented_enabled(config: Any) -> List[GapDeclaration]:
    """Declared-unimplemented/deleted items a config tries to enable."""
    return [
        d for d in DECLARED_DEGRADATIONS
        if d.status in REFUSED_STATUSES and d.config_flag
        and bool(_config_value(config, d.config_flag))
    ]


def assert_no_unimplemented_enabled(config: Any) -> None:
    """Gate refusal: enabling an unimplemented item raises, with reason."""
    bad = unimplemented_enabled(config)
    if bad:
        detail = "; ".join(
            f"{d.config_flag}=True but {d.name} is {d.status}: {d.reason}"
            for d in bad
        )
        raise ValueError(f"declared-gap gate refusal: {detail}")


def checkpoint_handling(key: str) -> Optional[GapDeclaration]:
    """Declaration covering a checkpoint key, or None if undeclared."""
    for d in DECLARED_DEGRADATIONS:
        if any(key == p or key.startswith(p) for p in d.checkpoint_prefixes):
            return d
    return None


def classify_checkpoint_keys(
    missing: Iterable[str], unexpected: Iterable[str]
) -> Dict[str, Any]:
    """Split missing/unexpected keys into declared vs undeclared.

    Declared keys carry their handling; undeclared keys must fail the
    round-trip gate (missing == [] and unexpected == [] after declared
    migration handling is applied by the caller)."""
    def split(keys: Iterable[str]):
        declared, undeclared = [], []
        for k in keys:
            d = checkpoint_handling(k)
            if d is None:
                undeclared.append(k)
            else:
                declared.append({"key": k, "declaration": d.name,
                                   "status": d.status, "handling": d.handling})
        return declared, undeclared

    dm, um = split(missing)
    du, uu = split(unexpected)
    return {
        "declared_missing": dm, "undeclared_missing": um,
        "declared_unexpected": du, "undeclared_unexpected": uu,
        "passed": not um and not uu,
    }
