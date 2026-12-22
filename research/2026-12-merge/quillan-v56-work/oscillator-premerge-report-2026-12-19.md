# Oscillator Pre-Merge Report — 2026-12-19
Config oscillator-premerge-ab-config-2026-12-19.json sha256 verified exact 2602eae1864e49bbed2cca444f1bbab907cc0239867851896c0eb6d228935f71, JD approved 15:55 EST. Gains alpha/beta/theta0.1 delta0.05 gamma0.05 budget0.5. Integration donor_band_weights+smooth beta, gamma selection, shape_projected_layer, merge_alpha_schedule, embed oscillator pair weights. Substrate donors/quillan_mini_oscillator_substrate_a1.safetensors sha256 b915f0dacfc8bb3f44ceefb3828985f9541a9df12d06e644ac39c9759444c377 params 599,064,677 exact.
Gate same CPU slice heldout2/497 anchor2/465 seq512 vs baseline slice 5.9394/5.5617, ABC full 5.5782/5.4497 not comparable.
Backbone sweep embed0.1:
alpha0 CE5.9342 PPL377.7 anchor5.5772 nonloop " to the same case. The reader is not a good, and the reader is"
0.02 8.6873/5927 anchor8.2740 loop " is"×16
0.05 8.6125/5500 8.4767 loop "("
0.1 8.6155/5516 8.5168 loop
0.2 8.5768/5307 8.3630 loop "and"
0.35 8.7002/6004 8.4696 loop
0.5 9.0048/8142 8.7227 loop
1.0 9.0966/8925 9.1505 loop ","
Baseline non-osc: alpha0/embed0.1 CE5.9316 anchor5.5813; alpha0.02 CE8.8160. Oscillator embed arm slightly worse held (+0.0026) better anchor (-0.0041); backbone destruction slightly less at 0.02 (-0.13 CE) but still +2.75 vs owner, looping, kill criteria fail all nonzero.
Verdict: oscillator pre-merge at approved gains does NOT achieve knowledge transfer / donor model-card bar. Projection incompatibility dominates band shaping. No adoption/training/push. Raw osc-merge-sweep.jsonl.
