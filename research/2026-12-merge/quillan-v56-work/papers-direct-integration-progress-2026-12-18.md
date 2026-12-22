# Direct-integration progress — Dec 18 2026 (build copy only, no training/push)

## System prompt lock (JD Dec 18 2:58 AM)
- src/quillan_system_prompt.py: ModelfileSystemPrompt frozen dataclass +
  SystemPromptLock set-once; mutation raises SystemPromptLockedError.
- oni config system_prompt_text/system_prompt_token_ids (modelfile/deploy
  only); model freezes lock at construction; system_prompt property
  read-only (no setter); generate_chat(user_tokens) has NO system
  parameter, assembles [modelfile system]+[sanitized user], reserved
  bos/pad ids stripped from user stream; user role=system demoted to user.
- tests/test_system_prompt_lock.py 5/5: override demoted, mutation raises,
  forgery stripped, hash stable, no system param.

## Phase 0 honesty relabel — DONE
137 = 78 model-slot + 59 harness; 78 = 76 coverage-eligible + 2 declared
none (127,154). quillan_registry.py canonical sets, paper_wiring
classification + call_site_report/CallSiteTracker (invoked, not registry).
tests/test_direct_harness_relabel.py ALL PASS (37 checks).
Remaining: physical deletion invented-stub factories 67/119/128/131/136/156
(claim disabled, zero coverage); harness move to src/harness phase 8.

## Phase 1 verify incumbents — DONE (local)
97 GQA: native SDPA enable_gqa, compact KV cache, repeat_interleave only
legacy moba/couil/flash paths (oni CausalSelfAttention.forward).
89 SDPA parity test; 105 recurrence tests 7/7; 101/146/149 single-count
(see below); 61/157 ternary/STE parity; 83/84 ES guardrails verified.
tests: direct_attention 4/4, phase3 11/11, phase4 7/7, phase2 10/10,
lane_a attention PASS.

## Phase 2 cheap direct wins — PARTIAL
Done: 27 recirculation alpha0 identity + called in forward; 37 loopback
identity+grad, called in recurrence pass; 103-vs-149 resolved algebra
(CV2 = Switch-1 dense, exclusive select_balance_loss, oni balance_mode
default switch = plan pick, JD flip available); 65 Hadamard declaration
inert-loud/site-gated; 60 INT4 site API; 62 two-stage WD bug fixed +
logged; 13+150 memory launch gate pre-alloc; 12 NVFP4 quarantine
RHT/SR only, FP4 export raises; 146 z-loss, 49 CCRL single-count audit,
entropy-bonus zeroed when CCRL on (joint target declared).
Blocked oni wiring: 65/60 declared-site consumption in BitLinear/
_quantize_act; 106 local-CE, 116 prefix cache, 9 decode scheduler,
1 profiler not yet.
WARNING: runner new cfg keys (two_stage_wd_*, memory_budget_gb) and oni
balance_mode change config hashes — prior approvals (incl CCRL A/B
adefb05d/cd1fedc4 if tarball rebuilt from current build) must re-verify
hash before launch; mismatch = stop, JD re-approve.

## Phase 3 loss/RL — math DONE, runner infra BLOCKED
74 GRPO, 71 DAPO, 77 DGPO (formula verified arXiv:2605.03327),
dgpo_dapo_loss production composition, one-RL-owner validator,
3 Proxy-KD conditional-inert exact CE + loud telemetry.
tests/test_direct_losses.py 8/8, p1_losses 14/14.
Blocked: runner rollout/old-logp/action-logp/group rewards (oni RL block
uses greedy max-logp proxy, beta_kl hardcoded 0); 17 OPD teacher;
32/162 formula scope; 36/78/133 aux one-at-a-time GR sweep real Mini.

## Phases 4-8 — NOT DONE, gated
4 structure 75/104/85/99/111 trials; 5 mixer 15 MLA/95 S6/26/38/43/4/35
(8/31 rejected per bindings unless JD waives); 6 optimizer 44/110/118/
73xor160/82; 7 engine 63/40/76/residency; 8 harness build-out + 22 data.
GPU A/B configs prepped ~/workspace/quillan-v56-work/direct-ab-configs/
(10 configs, launched:false, JD exact approval required).
Exclusive picks used = plan recommendations, each flippable by JD:
149 balance, 71+77 RL, 61 ternary/12 quarantine, 97 mixer, 14 ES.

## Phase 2 leftovers + Phase 4 structure — Dec 18 2026 ~11:07 EST pass
Build copy only; no training/GPU/push; no added parameters; dense-pull held;
all defaults identity/legacy-parity. Adoption of every trial knob below
still requires JD-approved GPU A/B (configs in direct-ab-configs/).
- 60 a4.8 INT4 act site DIRECT: BitLinear(act_bits=4) + PackedTernaryLinear
  (act_bits=4) forward; cfg activation_quant=int4 wires all 4 packed sites
  (attn c_attn/c_proj, moe c_fc/c_proj); math (beta/sqrt7)*RoundClip(
  sqrt7*x/beta,-8,7) clipped-STE; TopK form rejected. Default int8 exact.
- 65 H-BitLinear DIRECT: BitLinear(hadamard_block) y=(W H^T)(H x) ternary
  rotated W + INT4 rotated x, unquantized exact identity; packed Wo/Wdown
  sites already hadamard-wired, now INT4 under activation_quant=int4 +
  ternary_hadamard_projections=out_down (exclusive per site vs 60).
- 104 cluster pull DIRECT: cluster_factorized_pull in PersonaPullGate.forward
  (use_mohge_cluster_pull), alpha_e=alpha_cluster*alpha_within, partition
  (17,17) declared, taus=1 exact flat-softmax identity, grad to all logits.
  Refusal removed; gap declaration updated to implemented_flag_off_identity.
- 99 depth-demand DIRECT (no skipping): depth_demand_coeff (0 identity);
  demand=sigmoid(moe_gate(x)), per-token tau_eff=tau*(1+coeff*(0.5-demand))
  in UnrolledCouncilMoEBlock.forward; all 34 compute every token, pull>0.
- 85 EvoMoE spawn DIRECT init: UnrolledCouncilMoEBlock.evo_spawn_init,
  pair child<=beta*parent+(1-beta)*child_pre same-shape params only
  (MoDSE rank-mismatch skipped+counted), beta=0 identity, cosine stats;
  construction call site under use_evo_moe_anti_homogeneity_spawn.
  Refusal removed; gap declaration updated.
- Tests: tests/test_direct_phase4_structure.py 7/7 (identity/parity, grad
  flow, dense pull>0, param counts unchanged, config gates fail loud).
  Regressions: test_system_prompt_lock 5/5, test_direct_quant_optimizer
  8/8, test_phase3_dense_pull 11/11. test_gap_forward_triage 7/8:
  forward_excepts inventory assert stale pre-existing (expects 79 fwd/aux
  handlers + 92 record calls; measured 69 + 82; this pass added/removed
  no except handlers) — inventory recount needed, not silently edited.
- Still blocked: 75 shared/segmented (exclusive vs 104, JD structure pick
  + GPU A/B; shared expert would add params unless rank-budget carved),
  111 danger penalty (exact formula unclear in source, flagged not invented),
  106 local-CE (amplification rule unclear + GR sweep real Mini),
  116 prefix KV cache (generate/KV plumbing), 9 decode scheduler, 1 profiler
  (harness), phases 5-8 as before. Counts unchanged in kind: these 5 move
  from stub/telemetry to direct-flag-off; harness 59 + declared-none honest.
- Hash warning stands: new cfg keys (pull_cluster_*, depth_demand_coeff,
  evo_spawn_beta, activation_quant int4) change config hashes; re-verify
  before any launch, mismatch = stop for JD re-approval.
