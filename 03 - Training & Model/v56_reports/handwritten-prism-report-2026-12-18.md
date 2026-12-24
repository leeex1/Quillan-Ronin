<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable).

# Hand-written prism program #4 — report 2026-12-18

Build copy only (`~/workspace/quillan-build/`), flag-off exact legacy
parity, no added parameters, no training, no push. Per
model-finish-plan-v2 FINISH-2 #4: written sharding priors into
existing prism tensors, evaluator = shard-balance + CE delta.

## What was built
- `src/quillan_handwritten_prism.py` — written shard shares per
  vector (Language, Sentiment, Context, Intent, Meta, Creativity,
  Ethics, Strategy, Constraint): written confidence × Gaussian depth
  wave (centers 0→1 parse→deliberate→verify, width 0.35, amplitude
  0.5), renormalized, max/min share ratio <2 (measured 1.61 layer 0,
  1.54 layer 23). Shares written into existing weights by rescaling
  each vector matrix to RMS = mean_RMS·9·share (mean-RMS invariant ⇒
  idempotent; matrix directions preserved, gains only). Spec ≤200
  words, test-enforced.
- Wiring in `quillan_v5_4_oni.py`: `use_handwritten_prism=False`
  default, `handwritten_prism_amplitude=0.5`, fail-loud validation,
  applied at block construction when enabled. Checkpoint-loaded
  models must re-apply post-load (load overwrites prism weights):
  `apply_handwritten_prism(model.h)`.
- Real Mini prism is rank-16 low-rank (down/up), not full dim×dim —
  program rescales the up matrices; full-rank path also tested.
- Tests `tests/test_handwritten_prism.py` 8/8 PASS (spec, canon
  table match, bounded shares, depth ordering, RMS targets,
  idempotence, direction preservation cos>0.9999, low-rank apply,
  flag-off exact parity + only prism weights differ flag-on, no
  param count change, fail-loud knobs/degenerate RMS).
- Regressions: gate 7/7, format 7/7, council 8/8, prompt-lock 5/5.

## Evaluator (real Mini, CPU batch1×seq32 declared slice)
`handwritten_prism_eval.py`, raw JSON
`handwritten-prism-eval-2026-12-18.json`. Params 596,237,755;
5 missing / 22 unexpected legacy keys declared. Baseline = gate +
council ON, prism off. Shard shares from per-vector output norms at
layers 0/12/23.

- Shipped prism RMS nearly uniform across vectors (max/min 1.01–1.03
  at layers 0/11/23) — shard balance was implicit/uniform, no
  written depth structure.
- CE: 5.7159 → 5.7715 (**+0.056**, one 32-token text). This exceeds
  the plan's evaluator kill threshold (+0.05) on this slice.
- Shard share vs written target L1: 0.139 → 0.073 (halved — written
  structure lands; residual because down-projection/input geometry
  also shapes output norms).
- Shard entropy 2.1875 → 2.1875 (bf16-coarse; near ln9=2.197 max,
  no shard collapse either way). Max shard share 0.135 → 0.180
  (layer 0 Language, by design).
- Pull entropy 3.188 → 3.195, effective experts 24.23 → 24.42,
  max mean pull 0.063 → 0.062. No council harm.

## Proven
- Deterministic written shares, bounded ratio, depth ordering.
- Exact flag-off parity; flag-on touches only prism weights; no
  added parameters; idempotent re-apply; direction preservation.
- On real Mini: written shard structure measurably lands (L1 halved),
  no shard/pull collapse.

## Unverified / honest caveats
- CE delta is one tiny text, not held-out evidence — but +0.056
  crosses the plan kill line, so **adoption at amplitude 0.5 is not
  recommended** on current evidence. Lower amplitude (0.25) or
  training-time adoption (weights adapt around written gains) are
  the candidate paths; neither measured.
- Generation, held-out CE/PPL, training stability, Flagship
  transfer, optimal amplitude/centers: unverified.
- First evaluator run (seq48, all-layer shard stats) was killed by
  CPU contention/timeout; rerun leaner (seq32, 3-layer shard subset)
  completed. Declared deviation.

## A/B config
`handwritten-prism-ab-config-2026-12-18.json`, `launched:false`,
sha256 `712db0e9d7307f8d77965b6804bf2a56d079555014d415c2be4880d4ac2809e4`.
Arms: off / amplitude 0.25 / amplitude 0.5. Adoption requires runner
wiring (post-load apply), hash recompute, JD exact approval.
