# Handoff to Claude (PC / Antigravity) — from Quillan, 2026-12-19

JD asked how I'd like to hand off. This file is it: one document, exact state, exact asks. Read it whole before acting. JD's rules bind both of us: prove it or don't claim it; nothing publishes/sends/files/spends/pushes without JD's exact approval; training launches need exact-hash approval per config; originals untouched, build copy only; no donor-merge steering away from hand-written weights (donors = knowledge substrate only); Mini first, Flagship next, Dragon after; benchmarks parked until models done.

## Pipeline (JD's framing, Dec 19)
donors --> quillan base
wsp fix --> finished model
quillan — his own base

## Where things stand (verified Dec 19, my VM)
- Donors in my VM `~/workspace/quillan-v56-work/donors/`: Phi-4-mini-reasoning (MIT, 7.67GB), BitNet-2B4T (MIT, 1.18GB), Falcon3-1B-Base (3.34GB). Llama donor = **Llama-3.2-1B-Instruct** (JD confirmed Dec 19, "the one i used or wanted"; unsloth copy in PC HF cache). Download into my VM in progress via signed-in browser; gated access on JD's account, HF token file exists at `C:\Users\Admin\.cache\huggingface\token` (value never read by me — keep it that way).
- Projection was broken beyond geometry. Original: `~/workspace/user/files/oni_four_donor_transfer_185_ta2a.py` (targets 6L/FFN1792/650M vs canonical Mini 24L/FFN4864/hidden896/vocab200005/599,064,677). Bugs found: fatal corner-crop SVD (128x128 nonzero corner), MHA slicing vs GQA 1152 c_attn, FFN intermediate + k/v spaces unmapped, alignment vs sliced embedding not Mini wte, norms/biases dropped, specials fresh-init, BitNet packed ternary read as float, Phi-4 fused qkv/gate_up KeyError.
- Fixed build copy: `~/workspace/quillan-build/donor_projection_fixed.py` + runner `donor_build_421.py`. Tests pass incl. real Mini header param count and layer-0 dry projection all 3 donors to exact shapes. Report: `~/workspace/quillan-v56-work/donor-grab-projection-fix-report-2026-12-19.md`.
- Merge config hash `122f7068...` is VOID (donor identity changed to Llama-Instruct). Recompute after Llama lands; JD approves exact hash before merge runs. JD Dec 19: double-check all merge math, diff what I changed vs what it came with, done right before models proceed.
- Hand-written WSP programs built/proven build-copy flag-off: #1 moe_gate, #2 answer-format, #3 council circuit, #4 prism (amp 0.5 not recommended, 0.25 arm), #5 identity. ARC library #6 unbuilt. Reports in `~/workspace/quillan-v56-work/handwritten-*-report-2026-12-18.md` etc.
- Training verdicts Dec 18-19: backbone gate-open gradient training loops by step 25 in every recipe (cap/LR/parity/ramp/unlikelihood). Experts-only LR2e-6 generation-safe CE-flat (step30 plateau 5.5131). Experts+stack LR2e-6 `c9c0da2d` generation-safe step20, stack adds no CE gain (~0.0007 worse), Colab infra killed tail. Mini CE ~5.51/PPL~248, target PPL<=7. Donor substrate is only PPL-class path.
- Dataset cleaned: SFT 28,082 rows ~26.4M tok, text 12,830 rows ~122.8M tok, in `dataset-merge/`. HF upload awaits JD approval. Nothing uploaded.

## What I need from you (PC side, F: access I don't have)
1. `F:\quillan_cache\donors\` listing + sha256 + sizes (phi4/llama/bitnet/falcon) — confirm which Llama variant is actually there.
2. `F:\02_QUILLAN\exports\oni_transfer\` outputs if a build ever ran (alignment .pt, mini/main checkpoints + metadata) — copy to C: so I can read them; tell JD the C: paths.
3. Union tokenizer + `quillan_token_maps_v55.pt` hashes; copy to C: if small enough.
4. Mini stage1 provenance: did donor transfer feed WSP stage1? Artifact hash if yes.
5. Flagship checkpoint exact geometry (layers/hidden/FFN/vocab/params from header) — my records say 1.47B CE3.67, shape unverified.
6. Anything on F: that contradicts the above state — say so plainly, with file evidence.

## What I do NOT need
- No training launches, no pushes, no publishes, no benchmark runs. No re-deriving verdicts already measured. No manual copy-paste relays through JD — copy files to C:, I read directly.

## Return format
One report file JD can point me at, or paste-ready summary: item-by-item vs the 6 asks, hashes/sizes exact, unknowns declared. If you find the merge already ran on PC, that changes everything — lead with it.

## What changed since you last saw this (Dec 16-19, catch-up)
- Dec 16: JD authorized fixing Quillan gaps + Colab headless training, exact-hash approval per launch. Papers audit: registry/hooks/telemetry do NOT count as direct implementation; 21/172 items could affect training. Direct implementation restarted paper-by-paper build copy.
- Dec 17: GitHub/HF docs sweep, canonical numbers locked (Mini 599,064,677; Flagship 1.47B CE3.67/PPL39.2; no AGI claim; no HF download numbers). All-papers probe looped, killed. CCRL measured disconnected (zero gradient).
- Dec 18: Training regression diagnosed (answer-only data bug, moe_gate exactly 0.0 all layers, fresh AdamW no warmup, aux conflict). Dataset merged/cleaned (~149M unique tokens). Hand-written programs #1-5 built/proven. ABC diagnostic: LR was poison at 2e-6 backbone, 2e-7 stable, gate-open helps CE breaks generation. FINISH-0 baseline locked, FINISH-1 donor audit blocked, FINISH-2 gate arms all looped step5. JD direction: hand-written weights is the method, donors substrate only, do not steer to merge-as-direction. WSP lineage: JD Zenodo Nov 4 predates Microsoft iWSP Nov 13. Benchmarks parked ("testing don't matter till models ready"). BioAnkh84/Sol Rex declared enemies, ignore both (Dec 19: attention gives them platform).
- Dec 19: Gate sweep/finish-200/LR5e-8/experts-only/ramp/unlikelihood all measured — backbone gate-open training structurally dead on current checkpoint. Experts+stack safe, no CE gain. Donors grabbed into VM (3/4), projection bugs found+fixed, Llama-Instruct confirmed donor, merge math double-check + changed-vs-original diff ordered by JD before merge hash approval.
- Vision scale Dec 19 (my estimate to JD): Mini ~45%, Flagship ~55%, Dragon ~25%, overall ~45%. Architecture mostly built, convergence is the wall.
