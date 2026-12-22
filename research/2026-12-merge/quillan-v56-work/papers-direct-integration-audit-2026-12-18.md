# Papers direct-integration audit — Dec 18, 2026 (read-only)

JD direction: actual math/technique integrated into model reality,
NOT hooks/sidecars. Scope: 148 flag-gated registry hooks + 24 prior
direct = 172. Sources: ALL-PAPERS-INTEGRATION-MAP.md, COVERAGE-AUDIT.md,
PAPER-DIRECT-MAP.md, src/quillan_paper_wiring.py, wire lanes, oni
(src/quillan_v5_4_oni.py), runner (training/colab_runner.py).
No code edited, no training run for this audit.

## Plain verdict

**Mostly hooks. Real direct math is the minority.**

| Category | Count | Meaning |
|---|---:|---|
| (a) True direct math in forward/loss/optimizer path when enabled | 19 | all from the 24 prior direct; 0 from the 148 registry |
| (b) Hook invoked in forward, modifies real tensors | 2 | papers 12, 95 only |
| (c) Telemetry / no-op / sidecar (never touches model tensors in situ) | 87 | 86 uninvoked + 117 invoked-but-identity |
| (d) Stub/partial integration (model-path technique exists as module, never invoked; or constructed-but-unused) | 64 | 59 registry + 5 prior |
| **Total** | **172** | 19+2+87+64 |

So: **21/172 (12%) can affect a training step today** when their flag/
weight is on. **151/172 (88%) cannot** — enabling their flag constructs
an object that the model and runner never call. The module math inside
many (d) items is real and unit-tested standalone; the *integration*
is the stub. That distinction is the whole finding: "implemented +
wired" in COVERAGE-AUDIT.md meant registered in a hook registry, not
executed in forward/loss/optimizer.

## The smoking gun (evidence)

- Registry: 148 flags = 103 int IDs + 4 EXTRA + 41 CK
  (`src/quillan_paper_wiring.py:1` docstring, asserts at :140-145).
  Every flag default OFF (`default_paper_flags()` :156-162);
  `build_paper_hooks()` :165-185 only *constructs* enabled hooks.
- Model forward invokes exactly three registry hooks:
  12 NVFP4-RHT `fused = _h12.apply(fused)` (oni:6607-6609),
  95 Mamba S6 `fused = _h95(fused)` (oni:6610-6612),
  117 Prophet `logits = _h117.apply(logits)` with in-code comment
  "margin telemetry, identity" (oni:6626-6628).
  `HIDDEN_HOOK_IDS=(12,43,95)`, `LOGITS_HOOK_IDS=(117)`
  (quillan_paper_wiring.py:148-150) — even 43, declared safe for
  forward, is never called.
- Runner only attaches: `model.attach_paper_hooks(_pf)` and logs
  count (training/colab_runner.py:1338-1344). No hook is called in
  the runner loss, optimizer step, data path, or eval. Grep for
  `paper_hook(` across src/+training/ returns only oni:6607/6610/6626
  call sites above.
- Wire-lane contract admits the design: "it does NOT edit or import
  oni.py / the runner; the integrator constructs hooks … and calls
  hook.apply(...) at each row's hook_point" (src/quillan_wire_lane_a.py:4-7).
  That integrator step happened for 3 of 148.
- Identity-at-init is universal by design (quillan_wire_lane_a.py:13-17):
  even invoked hooks start as exact identity (12 gate=0, 95 gate=0),
  so flag-on ≠ effect until a gate/weight is trained/moved — and for
  uninvoked hooks there is no gradient path to move it, ever.

## (a) True direct — 19 of 24 prior

In forward/loss/optimizer when enabled (file:line = consumption site):
3 Proxy-KD loss (oni:7140-7142, weighted oni:7327-7328; *needs teacher
logits — none wired, so inert until teacher supplied*), 8 MoBA-dense
zero-gate residual (oni:6400-6405), 14 EGGROLL ES generation
(runner:1434,1500-1548), 31 MemoryAttn zero-gate residual
(oni:6407-6411), 38 EnergyReasoner (oni:6393-6398), 49 CCRL
per-expert cost loss (oni:6840-6864, single-counted oni:7323-7324;
wiring fixed+verified Dec 17), 61 BitNet b1.58 BitLinear
(oni:1386ff, _weight_quant oni:1407-1413), 62 2B4T two-stage WD
(runner:1410-1413), 65 H-BitLinear Hadamard in BitLinear
(oni:1512,1663-1672; *conditional: ternary_hadamard_block default 0
oni:977, runner never sets it — only checkpoint config can*),
71 DAPO / 74 GRPO / 77 DGPO critic-free (oni:7104-7132, weighted
oni:7319-7322,7337-7338), 84 AWD anchor proximal (runner:1547-1548;
src/quillan_eggroll.py:221-246), 89 FlashAttention tiled
(oni:3842-3844), 101 MoDSE noisy gating + rank pairs
(oni:3891,929-930), 105 MoR shared-stack fixed-R recurrence layout
(oni:951,1172-1173 ban token-filter form; GRTRecurrence oni:64,4595),
146 ST-MoE z-loss (src/quillan_dense_pull.py:45,80-85; oni:4045,6726),
149 Switch balance (quillan_dense_pull.py:50,85; oni:4044,4095),
157 clipped STE (oni:984,1283-1296).

Caveats inside (a): 8/31/38 are zero-gate residual *add-ons beside*
attention, not replacements of the attention mixer; 3 and 65 are
conditional-inert as configured today; RL losses 71/74/77 need
old-policy/advantage inputs the current SFT runner does not supply.

## (b) Hook modifies real tensors — 2

12 NVFP4 RHT/SR post-stack (oni:6607-6609), 95 Mamba S6 channel
post-stack (oni:6610-6612). Both design-call, flag-OFF, identity at
init, appended after the stack rather than integrated into
BitLinear (12) or the mixer (95) where the techniques belong.

## (c) Telemetry/no-op/sidecar — 87

117 invoked identity telemetry (oni:6626-6628) + 86 never invoked:
1,2,4,9,11,13,18,19,20,21,22,23,24,25,28,30,35,40,41,46,47,51,54,
55,56,57,58,66,68,69,76,79,90,93,94,109,109x,116,118,120,124,124x,
129,134,138,139,140,141,143,144,150,150x,155,158,159, and CK:
ck-core-covenant/daemon/heartbeat/intent/walkthrough, ck-k13,k15,k17,
k19,k20,k24,k27,k37,k53,k55,k58,k61,k64,k65,k67,k73,k77,k95,k96,
k100,k101,k102,k103,k121,k122,k123,k127.
These are profilers, ledgers, benches, audits, registries, planners,
governors, eval gates, data dedup, music/geometry tools. Many are
legitimate *harness* math; none is model math, and several
(ck-k122/k123 formula-registry audits, 46/54/66/143 claim gates)
audit the paper system itself. Per JD direction they should leave
the model graph/registry count entirely and live as harness tools —
counting them as "papers implemented in the model" inflates coverage.

## (d) Stub/partial integration — 64

59 registry model-path modules never invoked:
7,15,17,26,32,36,39,42,43,44,53,57x,60,63,67,70,72,73,78,85,86,92,
97,99,100,102,103,104,106,107,110,111,119,122,123,126,128,131,132,
133,135,136,137,142,145,156,160,161,162, ck-core-8formulas, ck-k51,
k68,k71,k91,k98,k108,k110,k117.
5 prior constructed-but-unused / deferred:
27 Recirculation + 37 Loopback (constructed oni:4839-4842, no forward
call site), 75 DeepSeekMoE shared/segmented (declared
deferred_unimplemented, oni:956,1165-1166), 82 ES-at-Scale +
83 ES-Forgetting (imported oni:110, never called by runner; runner
ES is EGGROLL/AWD only).

## What direct integration requires, by subsystem (non-direct items)

Effort S=<1d, M=days, L=week+; risk = chance of CE/checkpoint damage.

- **Attention/mixer** (15 MLA, 43 circ-PC, 95→mixer, 97 GQA/SWA,
  119 projection, 26 dyn-compression, 122/123/126 wave blocks):
  replace/augment CausalSelfAttention internals, KV-cache shape
  changes, checkpoint migration. Effort L, risk HIGH (#97 already
  known GQA head mismatch at n_head=14). One mixer change at a time,
  A/B CE each.
- **MoE/router/pull** (32 PoEM, 53 dense-Gumbel, 67 unitary mix,
  72/111 danger penalties, 85 EvoMoE spawn, 92 Gumbel pull,
  99 depth-demand, 100 salvaged BitLinear-MoE, 103 noisy-pull CV²,
  104 cluster pull, 131 parliament, 132 flaw priors, 137 consensus,
  145 Kuramoto, 156 global gain, 161 balance, ck-k71/k98 pull mods,
  75 DeepSeek shared expert): hook into PersonaPullGate /
  UnrolledCouncilMoEBlock combine (oni:3871-3895,4030-4108), aux
  terms into _aux_losses/total_aux_loss single-counted. Effort M
  each, risk MED (pull distribution is load-bearing; dense-pull
  binding must hold — several are alternative pull rules, mutually
  exclusive, cannot all stack).
- **Loss** (17 OPD, 36 JEPA, 78 dream-diffusion, 86 formula aux,
  106 NITRO-D local CE, 128 calibration, 133 sub-terms, 135 anchor,
  136 governor penalty, 142 humility, 162 Seed-Thinking reward,
  ck-k91/k108/k117 aux): add term in _aux_losses + weight in
  total_aux_loss + runner config/hash + single-count audit (CCRL
  double-count lesson). Effort S-M each, risk MED (aux weight vs CE
  gradient scale — measure grad ratio like CCRL before training).
- **Optimizer/training loop** (7 allocator, 44 ActGra, 57x/60 quant
  sites, 73 DOS-Adam, 110 DFA credit, 160 ZeRO, 27/37 recurrence
  readout): runner optimizer-step surgery, param-group/state
  migration. Effort M-L, risk HIGH (silent optimizer mismatch =
  wasted runs). 73/160 only pay off multi-GPU/offload regimes.
- **Quantization/engine** (12→BitLinear, 57 budget, 63 bitnet.cpp
  GEMM, 70 DALI, 102 expert cache, 107 OD-MoE prefetch): BitLinear
  sites + quillan.cpp kernels + tok/s proof on JD hardware.
  Effort M-L, risk MED (parity bit-exactness).
- **Harness/eval/data** (all 87 in (c)): no model integration —
  move out of paper registry into harness, stop counting toward
  model coverage. Effort S (deletion/relabel), risk LOW.
- **Mutually-exclusive warning**: pull-rule items (53,92,104,132,
  145,156,ck-k71,k98), mixer items (15,95,97), and optimizer items
  (73,110,160) are alternatives, not a stack. "All papers on"
  simultaneously is architecturally incoherent for these groups;
  direct integration = choose per subsystem by A/B, others declared
  superseded. All-on attach also adds ~233.6M random-init params
  (Dec 17 measurement) — that alone invalidates checkpoint parity.

## Bottom line for JD

The build did the module math for most papers and then registered
148 hooks, of which 3 are called and 2 can move tensors. The 19
prior direct items are the real model. Everything else is either
harness tooling counted as model coverage (87) or real technique
code waiting for an integrator who never came (64). Fix order:
(1) relabel/remove (c) from model coverage, (2) integrate (d) by
subsystem with per-item A/B + grad-ratio measurement, choosing
among mutually-exclusive pull/mixer/optimizer alternatives,
(3) never report registry count as integration again — report
call sites in forward/loss/optimizer.
