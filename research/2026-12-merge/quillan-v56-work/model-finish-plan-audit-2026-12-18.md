<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable).

# Model Finish Plan Audit — 2026-12-18
Plan audited: `model-finish-plan-full-2026-12-18.md` (not edited). Sources: training diagnosis, CCRL A/B, gate/format/council reports, dataset-merge audits, papers audit/plan/progress, quillan-build maps/PHASE reports/coverage/WSP-scope, handwritten plan, benchmark design, Big Boy list, Grok triage, missing-pieces audit, MEMORY.md, memory/topics/quillan-project.md, memory/2026-12-18.md, repo clone `~/workspace/clones/Quillan-Ronin/README.md`.

## Verdict
Headline numbers/constraints mostly trace correctly. Plan is NOT yet executable as written: stale state items, phase-number collisions, already-built work re-queued, missing workstreams (donor execution, swarm/EGGROLL, tokenizer/KV, packaging/promotion, eval harness), and two direct contradictions (2M vs enforced 4096 cap; governance as model circuit vs system-level placement). Repo README also contradicts Dec-17 canonical numbers — plan follows canonical, README is stale.

## Claim table
| Claim | Plan says | Docs say | Verdict |
|---|---|---|---|
| Mini params | 599,064,677 / 596,237,755 live | Same; canonical counts dead tensors (MEMORY, topic) | match |
| Mini shape | 896/24L/FFN4864/vocab200,005/34 experts rank4 | Canonical block same (topic); rank default now MoDSE pair schedule (7,1)(6,2)(5,3)(4,4), uniform rank-4 legacy (PHASE3) | match, rank stale |
| Mini CE/PPL | 5.5117/247.6 current | v1 aux-inclusive baseline; v2 measured 5.5778/264.5; re-baseline required (CCRL, diagnosis §5) | mismatch context |
| Letter collapse | " A" 130/130 MMLU-val, mass 3.2% | 130/130 dev+validation; val slice n=50 A×50; mass 3.2% (format report) | mismatch scope |
| Flagship | 1.47B CE3.66983 PPL39.2453, 3B target | Same (MEMORY/topic) | match |
| Repo README sizes | (plan canonical above) | README: Mini 815M, Flagship ~1B/1.16B/1.2B, rank-8, Dragon PPL4.4029 claims | README mismatch/stale vs canonical |
| Defects | gate0.0, loader51.8%, AdamW no warmup, aux12-20%, eval aux, train/eval mismatch | All documented; warmup literally 1 step; aux current-build caveat omitted in plan | match, caveat missing |
| Gate #1 | grad7.28 mean0.041 entropy3.132→3.135 CE5.6527→5.5308 | Same, CE single 48-token text not held-out | match |
| Format #2 | mass3.2→61.3%, argmax0→96% | Like-for-like gate-on 3.4→61.3%, 2→96%; plan pairs gate-off baseline with gate+circuit | mismatch pairing |
| Council #3 | "building" | Built/evaluated: tests8/8 entropy3.135→3.200 eff23.0→24.5, adoption A/B not launched sha c1203cb8 | mismatch stale |
| Data | SFT28,082/26.4M text12,830/122.8M v2 25,393 sha6f11e83c HF pending | Same (dataset audit/MEMORY) | match |
| ABC configs | A CE-only2e-6 B aux2e-7 C gate-open, 20 steps probe/5 kill+0.10/loop/nonfinite | Same + C LR2e-6, anchor+0.10, C entropy/pull kill, hashes A1a178648 Bdd3936e2 C6eee9160 | match, details missing |
| ABC state | approved/launched | Diagnosis/MEMORY stale "awaiting/none launched"; approval JSONs jd_approved:true; JD approved Dec18 12:49 (memory log) | launched unverifiable in docs |
| Donor 4→2→1 | headline mechanism | JD direction Dec18; donors Phi-4-mini/Llama-3.2-1B/BitNet-2B4T/Falcon3-1B pooled (topic); README four-donor fusion "being implemented, do not claim complete"; no paper-map home (Proxy-KD/OPD blocked) | direction match, execution missing |
| Hand-write whole | behavior programs + fine-tune | JD: handwrite full weights/whole models 30-46min; handwritten plan limit: cannot hand-write 599M language weights | unresolved tension |
| Dense-pull | all34 every token, none zeroed | Dense only, no top-k/token skipping | match, wording incomplete |
| Ternary | program#8 verification | Strict ternary/scale-in/full arch every step; backbone-only export, FP embeddings/norms/router/prism/swarm; whole-model strict ternary FALSE today, BitLinear migration gap | weakened/understated |
| 2M context | target + architecture check, needle max feasible | Hard constraint + must work 128k deployed; BUT config gate rejects >4096, quillan.cpp seq≤4096, no 2M arch, KV multiplies with recursion slots | contradiction |
| No added params | rule | Rule + exceptions: recurrence +8/iter, 75 shared expert, memory tables charged; Flagship 3B scale-up conflicts fixed-size unless JD waives | match, exceptions missing |
| Full prompt | full, never simplify, identity in weights | ~152k tokens breaks 128k, tiered modelfiles+anchor prepped, lock done 5/5, modelfile uneditable user-side | direction match, deployment missing |
| Order | Mini→Flagship→Dragon | Same | match |
| Benchmarks | parked, never train test, smoke slices | Parked till done; visible/dev only, hidden once, HLE reporting-only, official protocol, Track A/B separate | headline match, discipline missing |
| PPL≤7 | Mini/Flagship exit | Same; Dragon gate unstated | match |
| Autonomy | requested ranges/thresholds | Current rule exact-hash per launch, adoption A/B+JD approval | requested, not granted |
| Papers lane | phases5-8 parallel | Papers-direct P0/P1 done, P2-P4 partial/blocked, P5-8 gated; counts 162=137+25, 137=78+59, 76 eligible, 172 registry 21/172 affect training, "127 wired" retracted | understated, counts missing |
| Exclusive picks | 75 vs104 etc JD decision | 104 already built flag-off, 75 blocked param-adding; ≥8 other groups (balance/RL/act-site/mixer/credit/optimizer/ES/offload/noise) | stale/incomplete |
| Program queue | council/prism/recurrence/E_ICE/identity/ternary/context/governance | Council Tristack exists + eval nondeterminism defect; prism no spec; recurrence GRT R=2 built unmeasured; CCRL49 built; identity lock done, circuits no home; governance harness/system-level never model coverage | duplication + placement contradiction |
| Swarm/EGGROLL/WSP | absent | Canon 35×272M=9.52B virtual, machinery built, real ES probe unrun; WSP-first, gradient lane LoRA ≤2 epochs scoped | missing + scope conflict |
| Tokenizer/KV | vocab only | 200,005 BPE unwired in quillan.cpp byte fallback not shipped; GQA KV done, recursion slots multiply KV, prefix cache blocked, lm_head 717MB/token | missing |
| Phase numbering | Phases0-7 | Three systems collide: finish-plan, Dec16 build 0-8, papers-direct 0-8 | contradiction risk |

## Plan edits needed, ranked
1. Fix stale state: council built/evaluated; Mini CE label v1/aux-inclusive + v2 5.5778/264.5; letter-collapse dev+val; format deltas like-for-like; ABC hashes/C-LR/anchor+C kill criteria; ABC launch evidence or label unverifiable.
2. Disambiguate phase systems (rename finish phases F0-F7; cite papers-direct/build phases explicitly).
3. Resolve 2M vs 4096 cap: KV math, RoPE scaling, gate-change JD approval, 128k-deployed gate — or declare 2M aspiration not exit gate.
4. Move governance demo out of model program queue to system/runtime/hardware harness lane with rm-demo criterion; council trace demo after non-looping.
5. Re-queue already-built items as measurement gates (recurrence CE-at-equal-compute, CCRL joint entropy target, council nondeterminism fix, ternary BitLinear migration, prompt lock banked); give prism/identity/donor specs or drop.
6. Add donor 4→2→1 execution/verification phase: donor identities, pairwise recipe, knowledge-only boundary test, substrate quality audit before fine-tune (not only on plateau).
7. Reconcile hand-write-whole vs language-weights limit + 30-46min claim kill test; declare gradient-lane scope vs WSP-first/LoRA≤2ep.
8. Papers lane rewrite: counts denominator, P2-P4 blockers, exclusive groups status, hash-freeze/re-verify-or-stop rule, F: unverified caveat.
9. Ternary/scale-in every-step constraint + scope; no-top-k/no-token-skip wording; entropy target declaration (docs ≥2.82 vs plan ≥3.0).
10. Autonomy: label ranges/thresholds ungranted; never-list add benchmark download/run, dataset upload, deletion, identity edits.

## Missing phases/workstreams to add
- Donor substrate execution/audit; swarm/EGGROLL real-model probe + evolution/repair; tokenizer BPE wiring + vocab consistency gate; KV/context engineering; eval harness build (loglikelihood adapter, local loader, lm-eval anchor, regression CI); ARC transformation library; random-init ablation + GRPO/DPO/continual decisions (missing-pieces ranking); system-prompt tiering/lock for Mini/Flagship; Dragon Falcon3 specifics; dataset HF upload/schema/chunking (JD approval); promotion from build copy + packaging GGUF/Ollama/.qlon/quillan.cpp + local-run gate (4GB VRAM/28GB RAM); post-finish docs sync HF/README/Pages/Grokipedia/Ollama/DeepWiki; canonical architecture page (parked by JD, note as parked); lineage/independent validation (low priority).
- Repo README canonical-number reconciliation (815M/1B/rank8/Dragon claims vs Dec17 canonical) — docs fix, JD approval for publish.

## Unverifiable / gaps
ABC launch state in docs; FFN4864 in papers slice (canonical topic only); F: formal-papers file-by-file; donor fusion completeness (README says in progress); Dragon native numbers.
