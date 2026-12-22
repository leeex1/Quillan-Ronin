# Retention/ablation fail diagnosis — cef96eed (2026-12-22)
Prep only. No launch/training/adoption. Artifact c95480f5 cef96eed, pooled-union CE 73.9354, ablation dCE phi4 -2.710 / llama +4.809 / falcon -3.957 / bitnet -3.454, looping 9/9, OOD 0/50.

## 1. Embed/logit scale — primary, proven by counterfactual
- Donor embed sample RMS: phi4 0.1714, llama 0.02138, falcon 0.05124, bitnet 0.9017 (42x spread). Embed vote preserved average donor projected row norm (d45 embed_vote), so donor scale spread + coverage count baked into wte row norms. wte is tied head.
- wte row norms: p5 0.448, p25 0.959, p50 1.795, p75 6.188, p95 9.790, max 16.208. By coverage mean: 1 donor 0.998, 2 donors 3.925, 3 donors 7.952, 4 donors 5.948. Row 279 norm 8.586.
- ln_f RMS 1.404 (quantile pool), multiplies final hidden before tied head.
- Union heldout main record (481 tok, base CE 73.839): logit max mean 82.71, logit std mean 6.967.
- Counterfactuals (same record unless pooled): logit scale 0.07 -> CE 12.145 (pooled union 12.213 at 0.07, 12.224 at 0.05, 12.526 at 0.10; ln(273648)=12.520 uniform). Head row-norm equalized to median -> CE 16.996 unscaled, 12.266 at scale 0.1. ln_f=ones -> 52.781 unscaled, 12.219 at 0.05.
- Verdict: logit scale explains ~61.7 of 73.9 CE. Residual signal is only ~0.31-0.37 nat below uniform — scale fix alone does not make it talk.
- Embed construction bug: final emb=(pairA+pairB)/2 with zero rows for uncovered pair; only total_cnt==1 rows restored exact, so rows covered by one pair only (2 same-pair donors) are halved. Falcon lm_head averaged into embed rows.

## 2. Alignment — weak, proven
- Basis = top-896 PCA eigvecs of donor embed covariance; orthogonal Procrustes of shared-token (58,896) projections to consensus. Residuals phi4 0.8531 / llama 0.8683 / falcon 0.8765 / bitnet 0.8033 => implied cosine 0.636 / 0.623 / 0.616 / 0.677 on shared embeds.
- Same embed basis assumed = residual-stream basis for every backbone layer/kind; no activation alignment, no Hungarian neuron/head matching (norm-signature sort + contiguous fold avg/sum instead).
- Vote: each donor matrix unit-RMS normalized, averaged 4->2->1, renormalized to target RMS. Uncorrelated donor directions shrink then get re-amplified to full target scale = noise at full magnitude.
- Diagnostic donor-contribution vs artifact cosine mean: phi4 0.4388, llama 0.4445, falcon 0.4430, bitnet 0.4388 (equal independent contributions would give 0.5); sign agreement ~0.421-0.423 all donors. No donor dominates; all equally diluted.

## 3. Alpha — not primary, calibration helps signal
- branch=0 (embed only): CE 231.19 unscaled, 13.531 at scale 0.05 (worse than uniform 12.520; embed self-similarity anti-predictive).
- branch x0.5: 128.73 / 12.287 scaled. Base alpha: 73.839 / 12.166 at 0.05. inv_alpha (undo c954 alphas): hidden RMS 4.377, CE 54.824 / 12.435 scaled — worse signal than base.
- Verdict: alpha suppresses branch increments (target 0.20) so residual is embed-dominated, but removing it degrades scaled CE. Keep alpha; recalibrate after embed fix.

## 4. Ablation/retention rulers — flawed as constructed
- G2 retention measures donor X vs its own ternary_deq Xt (quantization retention), NOT donor vs destination artifact. 93-100% does not prove merge retention.
- LODO ablation renormalizes: pair target_rms recomputed on survivor, stage3 unit-RMS vote, final renormalize. Removing a donor replaces it with amplified survivor at same RMS; embed/head (dominant failure) held exact. In saturated logit regime (max ~83) deltaCE sign tracks logit-scale/noise change, not knowledge. Hence 3 negative deltas; llama +4.809 is not proof llama alone is load-bearing knowledge.
- Correct LODO: zero the donor contribution with all scales/alphas/embed/head held exact, no renormalization; measure after head-scale fix (or at fixed calibrated logit scale reported alongside).

## Fix order (exact-hash config prep)
1. Embed/head: per-donor row-norm normalize to common target before vote; coverage-weighted mean (no pair halving); unique rows exact direction at common norm; falcon head separate ledger, not averaged into embed; ln_f RMS normalized to 1.0 pool. Tied head retained.
2. Alpha recalibrate on fixed embed (increment/xin <=0.20, floor 0.15).
3. Alignment sign/weight: per donor/layer/kind cosine to consensus; sign-flip negative, weight vote by max(cos,0); Hungarian matching for neurons/heads where fold currently averages. Report cosines; kill if mean shared-embed cos <0.60 after fix.
4. Re-run retention (true dest-space diagnostic + quantization retention labeled as such) and corrected LODO ablation (no renormalization). Proper-merge claim only if retention>=90, ablation dCE>=0.02 each donor, looping <9/9, pooled CE <=12.0 and logit std mean <=2.0.
