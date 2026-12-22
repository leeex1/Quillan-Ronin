# Retention/ablation prep — c95480f5 artifact cef96eed (2026-12-21, prep only, no launch)

Config: `full-ternary-merge-retention-ablation-config-2026-12-21.json`
Canonical SHA256 (json sort_keys, separators): `0f561fe684de6c160a28d925b16b168cae09655e6f1dce8cc6bd023201957326`
Approval phrase: **Approve retention ablation 0f561fe6**

Artifact verified at prep: cef96eed60d1efcab02710088c9deec4d3197a691e03563f9ec7594f950cf9b1, 1,330,964,597 bytes, 7,481 tensors, 665,048,805 params. Ledger 1,047 rows (phi4 194 / llama 146 / falcon 165 / bitnet 542).

## Design
- Retention >=90% ternary-native, each donor, backbone AND pooled backbone+embed scopes gated separately (embed cannot mask backbone loss). Energy retention 1-||X-Xt||^2/||X||^2, Xt = d45 two-plane ternary_deq; BitNet native unpack exact. Norms excluded declared. Final-signal cosine/sign diagnostic reported, no invented threshold.
- Ablation deltaCE >=0.02 each donor: leave-one-donor-out backbone reconstruction via exact d45 code path (single-donor pair rebuilt, untouched pair cache exact, final target RMS + c954 alphas + embed/norms/scaffold held exact), requantized+bf16 as artifact. Primary delta = pooled union heldout+anchor CE(lodo)-CE(full). No averaging across donors.
- CE probes: heldout2+anchor2 seq512 prefix-masked, like (mini tok, -30 bias >=200005) + union tok, finite gate, no absolute threshold invented.
- Looping: 9 prompts greedy48 union, prior is_looping definition, 9/9 = FAIL. OOD-50 reported, no threshold invented.
- Forward equivalence kill first: artifact-native (alpha baked, never reapply) must reproduce gen 279x48 + hidden RMS <=1.852 before any CE trusted. Backbone scope declared; no full-model claim.
- Local first: numpy streaming/chunked, checkpoint/resume. Local VM no torch/tokenizers at prep -> pure-python BPE with roundtrip kill, or tokenizers lib if present. GPU only on logged infeasibility proof (pilot projection >4h or OOM after chunking), then separate exact-hash approval; this config authorizes no Colab spend.
- Proper-merge claim only if G0-G5 all pass. Any fail: claim withheld, core bind blocked, verbatim numbers, next lever new exact hash.
