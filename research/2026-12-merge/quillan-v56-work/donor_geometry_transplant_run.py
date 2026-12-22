#!/usr/bin/env python3
"""Donor-geometry brain transplant, config 40131f13 (JD approved Dec19).
Exact donor shapes into Quillan body at donor geometry, no width crush.
Oscillator pre-transplant = shape_projected_layer band scaling,
Frobenius norm preserved per role (mandatory norm-match).
No training. Arms via argv; results appended jsonl."""
import dataclasses, gc, hashlib, os, resource, json, math, pathlib, random, sys, time
ROOT = pathlib.Path.home()/"workspace/quillan-build"
WORK = pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"training"))
import torch, torch.nn.functional as F
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from quillan_handwritten_oscillator import shape_projected_layer
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
torch.set_num_threads(2)

CFG_PATH = WORK/"transplant-donor-geometry-config-2026-12-19.json"
CFG_HASH = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()
assert CFG_HASH == "40131f1340b63a7aab4cfab03e651d9e55e5c9c85777693844bc9b4d0e7ef4bb", CFG_HASH

DONORS = {
 "llama": dict(layers=16, heads=32, kv=8, head_dim=64, theta=500000.0,
               eps=1e-5, rope_scaling={"factor":32.0,"high_freq_factor":4.0,
               "low_freq_factor":1.0,"original_max_position_embeddings":8192,
               "rope_type":"llama3"}),
 "falcon": dict(layers=18, heads=8, kv=4, head_dim=256, theta=1000042.0,
                eps=1e-6, rope_scaling=None),
}

def build(donor, council):
    d = DONORS[donor]
    raw = json.loads((WORK/"mini_ckpt/config.json").read_text())
    raw.update(dict(hidden_dim=2048, hidden_size=2048, n_layer=d["layers"],
        num_hidden_layers=d["layers"], ffn_dim=8192, intermediate_size=8192,
        first_dense_intermediate_size=8192, shared_intermediate_size=8192,
        n_head=d["heads"], num_attention_heads=d["heads"],
        num_key_value_heads=d["kv"], head_dim=d["head_dim"], vocab_size=200005,
        rope_base=d["theta"], rope_theta=d["theta"], rope_scaling=d["rope_scaling"],
        rms_norm_eps=d["eps"], router_mode="dense_pull", num_experts=34,
        body_carrier_mode=False, use_mod=False, use_mor=False, max_seq_len=1024,
        full_mode_every=1, use_diverse_moe=False, recirc_enabled=False,
        recirculation=False, use_evo_moe=False, expert_rank_mode="uniform",
        use_ste_scaling=False, use_handwritten_moe_gate=False, use_handwritten_prism=False,
        use_handwritten_oscillator=False, use_handwritten_council_circuit=False))
    fields = {f.name for f in dataclasses.fields(QuillanOniConfig)}
    cfg = QuillanOniConfig(**{k: v for k, v in raw.items() if k in fields})
    torch.manual_seed(1234); random.seed(1234)
    torch.set_default_dtype(torch.bfloat16)
    # Meta construct + materialize: avoids constructor init temporaries
    # (OOM at H2048 in 6GB). Graft params deterministic init in place.
    with torch.device("meta"):
        m = QuillanRoninOni(cfg)
    m = m.to_empty(device="cpu")
    m.lm_head.weight = m.wte.weight
    with torch.no_grad():
        for name, par in m.named_parameters():
            # respect identity-at-init design (constructor semantics)
            if name.endswith("lora_B") or "pull_gate.gate.weight" in name:
                par.zero_()
            elif "swarm.clone_coupling" in name:
                par.fill_(0.1)
            elif "swarm.clone_diversity" in name:
                par.normal_(0, 0.02)
            elif ".swarm." in name or name.endswith("lora_A"):
                par.normal_(0, 0.01)
            elif par.dim() >= 2:
                par.normal_(0, 0.02)
            elif "ln" in name or "norm" in name:
                par.fill_(1.0)
            else:
                par.zero_()
        for name, buf in m.named_buffers():
            if name.endswith("prior"):
                buf.fill_(1.0/34)
            elif name.endswith("pocket_dfa.B"):
                buf.normal_(0, 0.1)
            else:
                buf.zero_()
        # rope inv_freq recompute (llama3 scaling if configured)
        for blk in m.h:
            rope = blk.attn.rope
            hd = rope.inv_freq.shape[0]*2
            inv = 1.0/(float(cfg.rope_base)**(torch.arange(0, hd, 2).float()/hd))
            rs = cfg.rope_scaling
            if isinstance(rs, dict) and rs.get("rope_type") == "llama3":
                factor = float(rs["factor"]); old = float(rs["original_max_position_embeddings"])
                lo_w = old/float(rs["low_freq_factor"]); hi_w = old/float(rs["high_freq_factor"])
                wavelen = 2*math.pi/inv
                inv_llama = torch.where(wavelen > lo_w, inv/factor, inv)
                smooth = (old/wavelen - float(rs["low_freq_factor"]))/(float(rs["high_freq_factor"])-float(rs["low_freq_factor"]))
                smoothed = (1-smooth)*inv_llama/factor + smooth*inv_llama
                is_med = ~(wavelen < hi_w) * ~(wavelen > lo_w)
                inv = torch.where(is_med, smoothed, inv_llama)
            rope.inv_freq.copy_(inv.to(rope.inv_freq.dtype))
            rope._built_len = 0
    if council:
        cfg.use_handwritten_oscillator = True
        cfg.use_handwritten_moe_gate = True
        cfg.use_handwritten_prism = True
        cfg.use_handwritten_council_circuit = True
        from quillan_handwritten_gate import handwritten_moe_gate_weights as _gw
        from quillan_handwritten_council import handwritten_council_prior as _cp
        from quillan_handwritten_prism import apply_handwritten_prism_to as _ap
        with torch.no_grad():
            for i, blk in enumerate(m.h):
                w, b = _gw(2048, i, cfg.n_layer, target=0.05, modulation=0.5)
                blk.moe.moe_gate.weight.copy_(w.to(torch.bfloat16))
                blk.moe.moe_gate.bias.copy_(b.to(torch.bfloat16))
                blk.moe.pull_gate.prior.copy_(_cp(i, cfg.n_layer, amplitude=float(getattr(cfg, "handwritten_council_amplitude", 0.5)), num_experts=34).to(blk.moe.pull_gate.prior.dtype))
                _ap(blk.attn.prism, i, cfg.n_layer, amplitude=0.5)
    print("built", donor, council, "rssMB", int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0])//1024, flush=True)
    return m

def transplant(m, donor, osc):
    """Direct exact-shape copy, streamed. Returns stats."""
    d = DONORS[donor]; L = d["layers"]
    path = WORK/f"donors/{donor}/model.safetensors"
    stats = {"norm_ratio_max_dev": 0.0, "roles": 0}
    q = Tokenizer.from_file(str(WORK/"mini_ckpt/tokenizer.json"))
    dt = Tokenizer.from_file(str(WORK/f"donors/{donor}/tokenizer.json"))
    qv, dv = q.get_vocab(), dt.get_vocab()
    _fd = os.open(str(path), os.O_RDONLY)
    def evict():
        try: os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception: pass
    with safe_open(str(path), framework="pt") as f:
        def get(k): return f.get_tensor(k)
        with torch.no_grad():
            for i in range(L):
                p = f"model.layers.{i}."
                roles = {
                 "q": get(p+"self_attn.q_proj.weight"),
                 "k": get(p+"self_attn.k_proj.weight"),
                 "v": get(p+"self_attn.v_proj.weight"),
                 "o": get(p+"self_attn.o_proj.weight"),
                 "gate": get(p+"mlp.gate_proj.weight"),
                 "up": get(p+"mlp.up_proj.weight"),
                 "down": get(p+"mlp.down_proj.weight"),
                 "ln1": get(p+"input_layernorm.weight"),
                 "ln2": get(p+"post_attention_layernorm.weight"),
                }
                orig = {k: float(v.float().norm()) for k, v in roles.items()}
                if osc:
                    roles = shape_projected_layer(roles, i, L)
                for k, v in roles.items():
                    stats["norm_ratio_max_dev"] = max(stats["norm_ratio_max_dev"],
                        abs(float(v.float().norm())/orig[k]-1.0)); stats["roles"] += 1
                blk = m.h[i]; qd = roles["q"].shape[0]; kv = roles["k"].shape[0]
                blk.ln_1.weight.copy_(roles["ln1"]); blk.ln_2.weight.copy_(roles["ln2"])
                blk.attn.c_attn.weight[:qd].copy_(roles["q"])
                blk.attn.c_attn.weight[qd:qd+kv].copy_(roles["k"])
                blk.attn.c_attn.weight[qd+kv:].copy_(roles["v"])
                blk.attn.c_attn.bias.zero_()
                blk.attn.c_proj.weight.copy_(roles["o"]); blk.attn.c_proj.bias.zero_()
                blk.moe.c_fc.weight[:8192].copy_(roles["gate"])
                blk.moe.c_fc.weight[8192:].copy_(roles["up"])
                blk.moe.c_fc.bias.zero_()
                blk.moe.c_proj.weight.copy_(roles["down"]); blk.moe.c_proj.bias.zero_()
                del roles; evict()
            print("layers done rssMB", int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0])//1024, flush=True); m.ln_f.weight.copy_(get("model.norm.weight"))
            # streamed embed: exact rows, subword-mean fill norm-matched
            emb_s = f.get_slice("model.embed_tokens.weight")
            lm_s = f.get_slice("lm_head.weight") if "lm_head.weight" in f.keys() else None
            V = emb_s.get_shape()[0]
            def row(di):
                r = emb_s[di:di+1][0]
                if lm_s is not None:
                    r = ((r.float()+lm_s[di:di+1][0].float())/2).to(torch.bfloat16)
                return r
            norms = []
            for s0 in range(0, V, 8192):
                chunk = emb_s[s0:s0+8192]
                norms.append(chunk.float().norm(dim=1))
            med_norm = float(torch.cat(norms).median()); del norms
            mean_row = torch.zeros(2048)
            for s0 in range(0, V, 8192):
                mean_row += emb_s[s0:s0+8192].float().sum(0)
            mean_row /= V
            m.wte.weight.copy_(mean_row.to(torch.bfloat16).expand_as(m.wte.weight))
            print("embed stats done rssMB", int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0])//1024, flush=True); exact_pairs = [(qi, dv[t]) for t, qi in qv.items() if qi < 200000 and t in dv]
            for _n, (qi, di) in enumerate(exact_pairs):
                m.wte.weight[qi].copy_(row(di))
                if _n % 8192 == 8191: evict()
            print("exact done rssMB", int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0])//1024, flush=True); unmatched = [qi for t, qi in qv.items() if qi < 200000 and t not in dv]
            filled = 0
            for s0 in range(0, len(unmatched), 1024):
                batch = unmatched[s0:s0+1024]
                encs = dt.encode_batch([q.decode([qi]) or " " for qi in batch])
                for qi, e in zip(batch, encs):
                    if e.ids:
                        r = torch.stack([row(di).float() for di in e.ids]).mean(0)
                        n = float(r.norm())
                        if n > 0: r = r*(med_norm/n)
                        m.wte.weight[qi].copy_(r.to(torch.bfloat16)); filled += 1
            for j, qi in enumerate(range(200000, 200005)):
                m.wte.weight[qi].copy_(row(min(j, V-1)))
    stats.update(embed_exact_rows=len(exact_pairs), embed_subword_filled=filled,
                 embed_unmatched=len(unmatched), donor_vocab=int(V),
                 median_row_norm=round(med_norm, 4))
    evict(); os.close(_fd)
    del qv, dv, q, dt; gc.collect()
    return stats

def graft_bound(m, council):
    """Bound graft residual gains so donor body is not destroyed.
    council=False: prism w_gate=0, moe_gate=0 (pure donor body).
    council=True: prism w_gate x0.05, handwritten gate target 0.05 kept."""
    with torch.no_grad():
        for blk in m.h:
            if council:
                blk.attn.prism.w_gate.weight.mul_(0.002)  # prism out RMS ~0.0017 vs residual RMS ~0.02
            else:
                blk.attn.prism.w_gate.weight.zero_()
                blk.moe.moe_gate.weight.zero_(); blk.moe.moe_gate.bias.zero_()

# data / eval (same frozen split as prior gates)
ckpt = WORK/"mini_ckpt"
splits = json.loads((WORK/"donor-geometry-eval-records.json").read_text())
tok = Tokenizer.from_file(str(ckpt/"tokenizer.json"))
class Tok:
    def __call__(self, t, add_special_tokens=True): return {"input_ids": tok.encode(t).ids}
    def encode(self, t): return tok.encode(t).ids
    def decode(self, ids): return tok.decode(ids)
tokw = Tok()

def eval_ce(m, recs, n=2, seq=512):
    total = 0.0; ntok = 0; fin = True
    with torch.no_grad():
        for i in range(min(len(recs), n)):
            ids, labels = R.make_batch(recs[i:i+1], tokw, seq, "cpu", random.Random(0))
            out = m(ids)
            logits = out[0] if isinstance(out, tuple) else (out.logits if hasattr(out, "logits") else out)
            fin = fin and bool(torch.isfinite(logits).all())
            lp = logits[0, :-1]; lab = labels[0, 1:]
            for s in range(0, lp.shape[0], 64):
                chunk = lp[s:s+64].float(); cl = lab[s:s+64]
                mask = cl != -100
                if mask.any():
                    total += float(F.cross_entropy(chunk[mask], cl[mask], reduction="sum"))
                    ntok += int(mask.sum())
            del logits, out; gc.collect()
    return total/ntok, ntok, fin

def gen(m):
    ids = tok.encode("The council decides").ids; out = list(ids)
    with torch.no_grad():
        for _ in range(16):
            x = torch.tensor([out[-512:]], dtype=torch.long)
            o = m(x)
            logits = o[0] if isinstance(o, tuple) else (o.logits if hasattr(o, "logits") else o)
            out.append(int(torch.argmax(logits[0, -1])))
    g = out[len(ids):]; grams = [tuple(g[i:i+4]) for i in range(len(g)-3)]
    return tok.decode(g), any(grams.count(x) >= 3 for x in set(grams))

ARMS = {
 "llama_gate0":      ("llama", False, False),
 "llama_osc_gate0":  ("llama", True, False),
 "llama_osc_council":("llama", True, True),
 "falcon_gate0":     ("falcon", False, False),
 "falcon_osc_council":("falcon", True, True),
}

if __name__ == "__main__":
    seq = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    nrec = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    for name in sys.argv[1].split(","):
        donor, osc, council = ARMS[name]
        t0 = time.time()
        m = build(donor, council)
        params = sum(p.numel() for p in m.parameters())
        stats = transplant(m, donor, osc); print("transplanted rssMB", int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0])//1024, flush=True)
        graft_bound(m, council)
        m.eval()
        for p in m.parameters(): p.requires_grad_(False)
        gc.collect(); held, ht, f1 = eval_ce(m, splits["heldout"], nrec, seq); print("held done", held, flush=True)
        anch, at, f2 = eval_ce(m, splits["anchor"], nrec, seq)
        txt, loop = gen(m)
        r = {"arm": name, "donor": donor, "osc_pretransplant": osc,
             "council_graft": council, "params": params,
             "held_ce": round(held, 4), "held_ppl": round(math.exp(min(held, 20)), 1),
             "anchor_ce": round(anch, 4), "held_tok": ht, "anchor_tok": at,
             "finite": f1 and f2, "looping": loop, "gen": txt,
             "seq": seq, "nrec": nrec, "sec": round(time.time()-t0, 1), **stats}
        print(json.dumps(r), flush=True)
        with open(WORK/"donor-geometry-transplant.jsonl", "a") as fh:
            fh.write(json.dumps(r)+"\n")
        if council and seq >= 256:
            sd = {k: v.detach() for k, v in m.state_dict().items()
                  if (v.numel() > 1 or k.endswith("clone_coupling")) and k != "lm_head.weight"}
            out = WORK/f"donors/quillan_{donor}_geometry_council_transplant.safetensors"
            save_file(sd, str(out), metadata={"config_sha256": CFG_HASH, "arm": name})
            r2 = {"arm": name, "artifact": str(out),
                  "sha256": hashlib.sha256(open(out,"rb").read(1<<20)).hexdigest()+"-prefix1MB"}
            print(json.dumps(r2), flush=True)
            with open(WORK/"donor-geometry-transplant.jsonl", "a") as fh:
                fh.write(json.dumps(r2)+"\n")
            del sd
        del m; gc.collect()
    print("DONE")
