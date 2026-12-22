#!/usr/bin/env python3
"""5b3c36a5 alignment pilot. Forward-only calibration, no training.
GP kill gate before any full build. No adoption/push/publish/upload."""
import sys, json, hashlib, math, time, pathlib, gc
sys.path.insert(0, '/tmp/npblas'); sys.path.insert(0, '/tmp/tok')
import numpy as np
from scipy.optimize import linear_sum_assignment
import importlib.util
W = pathlib.Path(__file__).parent
OUT = W / 'full-ternary-merge-alignment-pilot-fix'; OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location('d45', W / 'full_ternary_merge_d45db917_run.py')
d45 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d45)
DONORS, H, FFN, L = d45.DONORS, 896, 4864, 24
KINDS = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
PILOT = [0, 11, 23]
EXPECT = '5b3c36a55c18d3639affb32476bae59b7d0e2ce553c79897efb1eef18aef1bd6'
gates = {}
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def gate(name, ok, **kw):
    gates[name] = dict(ok=bool(ok), **kw)
    (OUT / 'gates.json').write_text(json.dumps(gates, indent=2, default=str))
    log('GATE', name, 'PASS' if ok else 'FAIL', str(kw)[:900]); return bool(ok)
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def rms(X): return float(np.sqrt((np.asarray(X, np.float64) ** 2).mean()))
def cos_flat(A, B):
    a = A.astype(np.float64).ravel(); b = B.astype(np.float64).ravel()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))

# ---------- calibration prompts (fixed, shared word tokens, disjoint from CE eval) ----------
SENTENCES = [
 "the river carries cold water from the mountain to the sea",
 "people learn a language by listening speaking reading and writing every day",
 "the old bridge crosses the valley where the road turns toward the town",
 "science begins with a question and grows through careful observation and testing",
 "the farmer plants seeds in spring and gathers the harvest in autumn",
 "a good tool fits the hand and makes hard work feel simple",
 "the history of the city is written in its streets and stones",
 "music can carry memory across years and bring strangers together in song",
 "the engineer checks every measure twice before the machine begins to run",
 "light travels through empty space faster than any sound through air",
 "the child counts the stars and asks why the moon changes shape",
 "good bread needs flour water salt time and a hot oven",
 "the library holds maps letters stories and records of distant places",
 "when the wind rises the trees bend but their roots hold firm",
 "the doctor listens first then asks questions and studies the evidence",
 "trade moved along the coast in small ships carrying grain and cloth",
 "the garden grows best where sun rain and rich soil meet",
 "a clear argument states its claim gives reasons and answers objections",
 "the river bank was soft after rain and the path became mud",
 "workers built the tower stone by stone over many long years",
 "the mind remembers patterns and loses details that carry no meaning",
 "energy changes form but the total amount remains the same",
 "the market opens at dawn with fruit bread fish and flowers",
 "she wrote the letter slowly choosing each word with great care",
 "the forest floor is covered with leaves moss and fallen branches",
 "numbers describe quantity while geometry describes shape and space",
 "the captain watched the horizon for signs of the coming storm",
 "children learn fairness by sharing games rules and honest talk",
 "the desert is dry by day and cold under the night sky",
 "iron fades in wet air while gold keeps its bright surface",
 "the teacher drew a circle and showed how the radius divides it",
 "travelers crossed the plain following the river toward the distant hills",
 "the body heals through rest food sleep and time after injury",
 "language changes as people move trade marry and raise new generations",
 "the smith heats metal until it shines then shapes it with hammer blows",
 "rain falls on the roof and runs through pipes into the garden",
 "the artist mixes blue and yellow to make a deep green",
 "every living thing needs water food shelter and a safe place",
 "the law should protect the weak and limit the powerful alike",
 "waves wear the cliff slowly turning hard rock into sand",
 "the student solved the problem by breaking it into smaller parts",
 "fresh air and sunlight help the room feel clean and calm",
 "the village gathered in the square to hear news from the capital",
 "plants turn sunlight water and air into sugar and oxygen",
 "the road climbs through pine forest toward a high mountain pass",
 "honest work builds trust between neighbors friends and trading partners",
 "the clock marks hours while the calendar marks days and seasons",
 "deep water looks dark because little light returns from below",
 "the writer revised the draft cutting weak lines and strengthening the ending",
 "bees move from flower to flower carrying pollen on their bodies",
 "the treaty ended the war and opened the border to trade",
 "sound moves through air as waves of pressure reaching the ear",
 "the baker rises before dawn to light the oven and shape dough",
 "maps help travelers find roads rivers towns and safe crossings",
 "the heart pumps blood through vessels to every part of the body",
 "winter snow covers the fields and the lake freezes solid",
 "the judge weighed the evidence and listened to both sides carefully",
 "electric current flows through copper wire and powers the lamp",
 "the story begins in a small town beside a wide river",
 "careful records let future readers check what happened and why",
 "the moon pulls the ocean and creates the daily waves",
 "strong roots help the tree survive drought wind and flood",
 "the committee debated the budget before voting on the final plan",
 "gravity pulls objects toward the earth and holds the moon in orbit",
 "the morning light fell across the table and warmed the room",
 "a narrow path led through the fields toward the old mill",
 "the singer held the final note while the crowd listened in silence",
 "fresh snow covered the road and slowed every cart and horse",
 "the scientist recorded the result and compared it with earlier trials",
 "good questions open doors that quick answers often leave closed",
 "the river stone was smooth from years of running water",
 "she planted herbs beside the door where the sun reached first",
 "the train crossed the bridge as smoke rose into the clear sky",
 "every tool in the box had a place and a purpose",
 "the old sailor told stories of storms islands and distant ports",
 "clear water reflected the trees along the quiet lake shore",
 "the farmer repaired the fence before letting the cattle into the field",
 "a kind word can change the course of a hard day",
 "the architect drew plans for a house with wide bright windows",
 "rain softened the earth and the seeds began to grow",
 "the musician practiced scales each morning before the house rose",
 "strong bridges join places that rivers once kept apart",
 "the reader turned the page and entered another imagined world",
 "careful listening is the first step toward real understanding",
 "the mountain air was thin cold and clean above the valley",
 "she counted the coins and placed them in a wooden box",
 "the village school stood beside the church at the crossing",
 "warm bread and soup waited on the table after the journey",
]
exec(open(W / 'full-ternary-merge-retention-ablation-cef96eed/bpe_pure.py').read().split("if __name__")[0])
tok_u = BPE(str(W / 'union-tokenizer.json'))
maps = json.loads((W / 'union-tokenizer-id-maps.json').read_text())['donor_to_quillan']
inv = {n: {int(b): int(a) for a, b in m.items()} for n, m in maps.items()}
shared = sorted(set.intersection(*[set(v) for v in inv.values()]))
assert len(shared) == 58896, len(shared)
word_id = {}
for i in shared:
    s = tok_u.decode([i])
    if s.startswith(' ') and s[1:].isalpha() and s[1:].islower(): word_id[s[1:]] = i
period_id = tok_u.encode('.')[0]
assert period_id in shared
cal_ids = []
for s in SENTENCES:
    for w in s.split():
        assert w in word_id, w
        cal_ids.append(word_id[w])
    cal_ids.append(period_id)
# 8 chunks x 128 shared-token positions, same token strings every donor
cal_ids = cal_ids[:1024]
assert len(cal_ids) == 1024 and all(i in shared for i in cal_ids)
cal_text = ' '.join(SENTENCES)
cal_hash = hashlib.sha256(json.dumps(dict(sentences=SENTENCES, union_ids=cal_ids), sort_keys=True).encode()).hexdigest()
eval_recs = json.loads((W / 'donor-geometry-eval-records.json').read_text())
eval_text = json.dumps(eval_recs)
disjoint = all(s not in eval_text for s in SENTENCES)
(OUT / 'calibration.json').write_text(json.dumps(dict(sha256=cal_hash, sentences=SENTENCES,
    union_ids=cal_ids, chunks=8, chunk_len=128, disjoint_from_ce_eval=disjoint), indent=2))
log('calibration tokens', len(cal_ids), 'hash', cal_hash, 'disjoint', disjoint)

# ---------- G0 ----------
cfg = json.loads((W / 'full-ternary-merge-alignment-pilot-fix-config-2026-12-22.json').read_text())
canon = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
src_path = W / cfg['src_artifact']['path']; src_sha = sha_file(src_path); st = d45.ST(src_path)
dest = {k: st.shape(k) for k in st.keys()}; params = int(sum(math.prod(v) for v in dest.values()))
ledger = [json.loads(x) for x in (W / 'full-ternary-merge-embed-head-fix/ledger.jsonl').read_text().splitlines() if x.strip()]
g0 = gate('G0_inputs', canon == EXPECT and src_sha == cfg['src_artifact']['sha256']
    and len(dest) == 7481 and params == 665048805 and params <= 700_000_000
    and len(ledger) == 1047 and all(x['destination'] for x in ledger) and disjoint,
    config_sha256=canon, src_artifact_sha256=src_sha, tensors=len(dest), params=params,
    ledger_rows=len(ledger), unread=[], calibration_sha256=cal_hash, calibration_disjoint=disjoint)
if not g0: raise SystemExit('G0 FAIL')

# ---------- donor forward (native weights, forward-only) ----------
def gather_embed(name, ids):
    shp = d45.dshape(name, 'model.embed_tokens.weight')
    s = [ss for ss in d45.store(name) if 'model.embed_tokens.weight' in ss.header][0]
    raw = s.raw('model.embed_tokens.weight'); cols = shp[1]
    out = np.empty((len(ids), cols), np.float32)
    for j, i in enumerate(ids):
        u = raw[i * cols * 2:(i + 1) * cols * 2].view(np.uint16).astype(np.uint32) << 16
        out[j] = u.view(np.float32)
    return out
def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
def act_quant(x):
    m = np.maximum(np.abs(x).max(-1, keepdims=True), 1e-12)
    return np.clip(np.round(x / m * 127), -127, 127) * (m / 127)
def rope_freqs(name, hd, T):
    c = json.loads((W / f'donors/{name}/config.json').read_text())
    theta = float(c['rope_theta'])
    if name == 'phi4':
        rd = int(hd * c['partial_rotary_factor'])  # 96
        factors = np.array(c['rope_scaling']['short_factor'], np.float64)
        inv = 1.0 / (factors * theta ** (np.arange(0, rd, 2, dtype=np.float64) / rd))
        return inv, rd
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    if name == 'llama':
        factor, low, high, orig = 32.0, 1.0, 4.0, 8192.0
        wavelen = 2 * math.pi / inv
        smooth = (orig / wavelen - low) / (high - low)
        smooth = np.clip(smooth, 0, 1)
        inv = (1 - smooth) * inv / factor + smooth * inv
    return inv, hd
def apply_rope(x, name, hd, pos=None):
    T = x.shape[0]; inv, rd = rope_freqs(name, hd, T)
    ang = np.outer(np.arange(T) if pos is None else pos, inv); cos = np.cos(ang)[:, None, :].astype(np.float32)
    sin = np.sin(ang)[:, None, :].astype(np.float32)
    a = x[..., :rd // 2].copy(); b = x[..., rd // 2:rd].copy(); y = x.copy()
    y[..., :rd // 2] = a * cos - b * sin; y[..., rd // 2:rd] = b * cos + a * sin
    return y
def primary_layer(name, dl):
    n = DONORS[name]['layers']
    return max(0, min(n - 1, int(round((dl + 0.5) * n / L - 0.5))))
def native_matrix(name, layer, kind):
    X = d45.raw_module_matrix(name, layer, kind)
    if name == 'bitnet':
        part = 'self_attn' if kind in ('q', 'k', 'v', 'o') else 'mlp'
        sc = float(d45.dget(name, f'model.layers.{layer}.{part}.{kind}_proj.weight_scale').reshape(-1)[0])
        return X * sc * sc
    return X
def donor_forward(name, donor_ids_chunks, capture_dest_layers=()):
    c = DONORS[name]; hd = c['hidden'] // c['qh'] if name != 'falcon' else 256
    if name == 'llama': hd = 64
    eps = 1e-6 if name == 'falcon' else 1e-5
    cap_src = {primary_layer(name, dl): dl for dl in capture_dest_layers}
    captures = {dl: dict(res=[], q=[], k=[], v=[], neuron=[]) for dl in capture_dest_layers}
    # batch chunks flattened; block-diagonal causal mask; matrices loaded once
    pos = np.concatenate([np.arange(len(ids)) for ids in donor_ids_chunks])
    chunk_id = np.concatenate([np.full(len(ids), j) for j, ids in enumerate(donor_ids_chunks)])
    all_ids = [i for ids in donor_ids_chunks for i in ids]
    N = len(all_ids); x = gather_embed(name, all_ids)
    mask = (chunk_id[:, None] != chunk_id[None, :]) | (pos[:, None] < pos[None, :])
    for sl in range(c['layers']):
        if sl in cap_src: captures[cap_src[sl]]['res'] = x.copy()
        h = rmsnorm(x, d45.dget(name, f'model.layers.{sl}.input_layernorm.weight'), eps)
        hq = act_quant(h) if name == 'bitnet' else h
        q = hq @ native_matrix(name, sl, 'q').T
        k = hq @ native_matrix(name, sl, 'k').T
        v = hq @ native_matrix(name, sl, 'v').T
        if sl in cap_src:
            dl = cap_src[sl]
            captures[dl]['q'] = q.copy(); captures[dl]['k'] = k.copy(); captures[dl]['v'] = v.copy()
        qh = apply_rope(q.reshape(N, c['qh'], hd), name, hd, pos)
        kh = apply_rope(k.reshape(N, c['kvh'], hd), name, hd, pos)
        vh = v.reshape(N, c['kvh'], hd)
        rep = c['qh'] // c['kvh']
        kh = np.repeat(kh, rep, axis=1); vh = np.repeat(vh, rep, axis=1)
        att = np.empty((N, c['qh'], hd), np.float32)
        for hh in range(c['qh']):
            sc = qh[:, hh] @ kh[:, hh].T / math.sqrt(hd)
            sc = np.where(mask, -1e30, sc); sc -= sc.max(-1, keepdims=True)
            pp = np.exp(sc); pp /= pp.sum(-1, keepdims=True)
            att[:, hh] = pp @ vh[:, hh]
        a = att.reshape(N, c['qh'] * hd)
        if name == 'bitnet':
            a = rmsnorm(a, d45.dget(name, f'model.layers.{sl}.self_attn.attn_sub_norm.weight'), eps)
            a = act_quant(a)
        x = x + a @ native_matrix(name, sl, 'o').T
        h2 = rmsnorm(x, d45.dget(name, f'model.layers.{sl}.post_attention_layernorm.weight'), eps)
        if name == 'bitnet': h2 = act_quant(h2)
        g = h2 @ native_matrix(name, sl, 'gate').T
        u = h2 @ native_matrix(name, sl, 'up').T
        act = (np.maximum(g, 0) ** 2) * u if name == 'bitnet' else (g / (1 + np.exp(-g))) * u
        if sl in cap_src: captures[cap_src[sl]]['neuron'] = act.copy()
        d_in = act
        if name == 'bitnet':
            d_in = rmsnorm(act, d45.dget(name, f'model.layers.{sl}.mlp.ffn_sub_norm.weight'), eps)
            d_in = act_quant(d_in)
        x = x + d_in @ native_matrix(name, sl, 'down').T
        log('forward', name, 'layer', sl)
    xf = rmsnorm(x, d45.dget(name, 'model.norm.weight'), eps)
    finals = []; a0 = 0
    for ids in donor_ids_chunks:
        finals.append(xf[a0:a0 + len(ids)]); a0 += len(ids)
    return finals, captures
def donor_ce(name, finals, chunks):
    # next-token CE, tied embed except falcon lm_head; chunked vocab
    key = 'lm_head.weight' if name == 'falcon' else 'model.embed_tokens.weight'
    shp = d45.dshape(name, key)
    s = [ss for ss in d45.store(name) if key in ss.header][0]
    tot = 0.0; cnt = 0
    for hid, ids in zip(finals, chunks):
        X = hid[:-1]; tgt = np.array(ids[1:])
        mx = np.full(len(X), -1e30, np.float64); sm = np.zeros(len(X), np.float64)
        tgt_logit = np.zeros(len(X), np.float64)
        for r0 in range(0, shp[0], 4096):
            r1 = min(shp[0], r0 + 4096)
            E = s.rows_bf16(key, r0, r1)
            lg = (X @ E.T).astype(np.float64)
            m = np.maximum(mx, lg.max(1)); sm = sm * np.exp(mx - m) + np.exp(lg - m[:, None]).sum(1); mx = m
            sel = (tgt >= r0) & (tgt < r1)
            if sel.any(): tgt_logit[sel] = lg[sel, tgt[sel] - r0]
        nll = mx + np.log(sm) - tgt_logit; tot += float(nll.sum()); cnt += len(X)
    return tot / cnt, cnt

# sanity CE natural text own tokenizer + alignment captures on shared chunks
natural = ('. '.join(x[0].upper() + x[1:] for x in SENTENCES) + '.')[:4000]
sanity = {}; captures_all = {}
for name in DONORS:
    tok_d = BPE(str(W / f'donors/{name}/tokenizer.json'))
    _merges = json.loads((W / f'donors/{name}/tokenizer.json').read_text())['model']['merges']
    if _merges and isinstance(_merges[0], str):
        tok_d.ranks = {tuple(m.split(' ')): i for i, m in enumerate(_merges)}
    nids = tok_d.encode(natural)[:192]
    finals, _ = donor_forward(name, [nids])
    ce, cnt = donor_ce(name, finals, [nids])
    sanity[name] = dict(natural_ce=ce, tokens=cnt)
    log('donor sanity', name, 'natural CE', ce, 'tokens', cnt)
    chunks = [[inv[name][i] for i in cal_ids[a:a + 128]] for a in range(0, 1024, 128)]
    finals, caps = donor_forward(name, chunks, capture_dest_layers=PILOT)
    ce2, cnt2 = donor_ce(name, finals, chunks)
    sanity[name].update(shared_ce=ce2, shared_tokens=cnt2)
    captures_all[name] = caps
    log('donor captures', name, 'shared CE', ce2,
        {dl: {kk: list(vv.shape) for kk, vv in caps[dl].items()} for dl in PILOT})
    np.savez_compressed(OUT / f'captures_{name}.npz',
        **{f'dl{dl}_{kk}': vv.astype(np.float16) for dl in PILOT for kk, vv in caps[dl].items()})
    del finals; gc.collect()

# ---------- embed consensus / LOO targets ----------
emb_fixed = np.load(W / 'full-ternary-merge-embed-head-fix/embed_fixed.npy', mmap_mode='r')
bases_embed = {n: np.load(W / f'full-ternary-merge-d45db917/basis_aligned_{n}.npy') for n in DONORS}
target_norm = math.sqrt(H) * 0.02
def donor_embed_contrib(name, union_ids):
    rows = gather_embed(name, [inv[name][i] for i in union_ids])
    X = rows @ bases_embed[name]
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
    return (X / n * target_norm).astype(np.float32)
def loo_embed_target(name, union_ids):
    mean_all = np.array(emb_fixed[np.array(union_ids)], np.float32)
    return ((4 * mean_all - donor_embed_contrib(name, union_ids)) / 3).astype(np.float32)

# held-out shared-token embed Procrustes (fit half, test half)
rng = np.random.default_rng(0x5b3c); perm = rng.permutation(len(shared))
fit_ids = [shared[i] for i in perm[:len(shared) // 2]]
test_ids = [shared[i] for i in perm[len(shared) // 2:]]
heldout = {}
for name in DONORS:
    Xf = gather_embed(name, [inv[name][i] for i in fit_ids]).astype(np.float64)
    Yf = loo_embed_target(name, fit_ids).astype(np.float64)
    Xf -= Xf.mean(0); Yf -= Yf.mean(0)
    Yf /= np.maximum(np.linalg.norm(Yf, axis=1, keepdims=True), 1e-12)
    M = Xf.T @ Yf; del Xf, Yf; gc.collect()
    U, sv, Vt = np.linalg.svd(M, full_matrices=False); Q = (U @ Vt).astype(np.float32); del M, U, Vt
    cos_sum = 0.0; n_test = 0
    for a in range(0, len(test_ids), 4096):
        ids = test_ids[a:a + 4096]
        Xt = gather_embed(name, [inv[name][i] for i in ids])
        Yt = loo_embed_target(name, ids)
        P = Xt @ Q
        cos_sum += float((P * Yt).sum(1).astype(np.float64).dot(
            1.0 / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(Yt, axis=1), 1e-12)))
        n_test += len(ids)
    heldout[name] = cos_sum / n_test
    log('heldout embed cos', name, heldout[name])
heldout_mean = float(np.mean(list(heldout.values())))

# ---------- activation residual basis per donor/dest layer ----------
Q_act = {}
for name in DONORS:
    Y = loo_embed_target(name, cal_ids).astype(np.float64)
    Y -= Y.mean(0); Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    for dl in PILOT:
        X = captures_all[name][dl]['res'].astype(np.float64); X -= X.mean(0)
        M = X.T @ Y
        U, sv, Vt = np.linalg.svd(M, full_matrices=False)
        Q_act[(name, dl)] = (U @ Vt).astype(np.float32)
        # in-sample projected cos (diagnostic only)
        P = X @ Q_act[(name, dl)]
        pc = float(np.mean((P * Y).sum(1) / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(Y, axis=1), 1e-12)))
        log('basis', name, 'dest', dl, 'src', primary_layer(name, dl), 'proj cos in-sample', pc)
        del X, M, U, Vt, P; gc.collect()

# ---------- global Hungarian activation matching (pass1 proto, pass2 LOO proto) ----------
def norm_rows(X):
    X = X.astype(np.float32); X = X - X.mean(1, keepdims=True)
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
    return X / n
def match_to_proto(feat, proto):
    # feat (n,T) normalized, proto (seats,T) normalized; returns donor idx per seat
    C = feat @ proto.T
    r, c = linear_sum_assignment(-C)
    sel = np.empty(proto.shape[0], int); sel[c] = r
    return sel
def build_matches(feats, seats):
    # feats donor -> (n,T) normalized; returns donor -> donor idx per seat
    proto_parts = []
    for name in DONORS:
        F = feats[name]; rms_f = np.sqrt((F.astype(np.float64) ** 2).mean(1))
        top = np.argsort(-rms_f)[:seats]
        proto_parts.append(F[top])
    proto = norm_rows(np.mean(proto_parts, axis=0))
    sel1 = {n: match_to_proto(feats[n], proto) for n in DONORS}
    sel = {}
    for name in DONORS:
        others = [feats[o][sel1[o]] for o in DONORS if o != name]
        proto_loo = norm_rows(np.mean(others, axis=0))
        sel[name] = match_to_proto(feats[name], proto_loo)
    return sel
matches = {}; unmatched = {}
for dl in PILOT:
    # neurons
    feats = {n: norm_rows(captures_all[n][dl]['neuron'].T) for n in DONORS}
    matches[(dl, 'neuron')] = build_matches(feats, FFN); del feats
    # q subheads: feature flatten (T,64) per subhead, centered normalized
    def head_feats(kind, seats_kind):
        out = {}
        for n in DONORS:
            c = DONORS[n]; hd = c['hidden'] // c['qh'] if n != 'falcon' else 256
            if n == 'llama': hd = 64
            heads = c['qh'] if kind == 'q' else c['kvh']
            A = captures_all[n][dl][kind]  # T x heads*hd
            A = A.reshape(A.shape[0], heads, hd // 64, 64)
            A = np.transpose(A, (1, 2, 0, 3)).reshape(heads * (hd // 64), -1)
            out[n] = norm_rows(A)
        return out
    fq = head_feats('q', 14); matches[(dl, 'qhead')] = build_matches(fq, 14); del fq
    fk = head_feats('k', 2); fv = head_feats('v', 2)
    fkv = {n: norm_rows(np.concatenate([fk[n], fv[n]], axis=1)) for n in DONORS}
    matches[(dl, 'kvhead')] = build_matches(fkv, 2); del fk, fv, fkv
    for grp, seats in [('neuron', FFN), ('qhead', 14), ('kvhead', 2)]:
        for n in DONORS:
            total = {'neuron': DONORS[n]['ffn'],
                     'qhead': DONORS[n]['qh'] * ((DONORS[n]['hidden'] // DONORS[n]['qh'] if n != 'falcon' else 256) // 64),
                     'kvhead': DONORS[n]['kvh'] * ((DONORS[n]['hidden'] // DONORS[n]['qh'] if n != 'falcon' else 256) // 64)}[grp]
            unmatched[f'{n}:dl{dl}:{grp}'] = int(total - seats)
    log('matches dest', dl, 'done')
    gc.collect()

# ---------- dest-space contributions, LOO cos, Gram ----------
def contribution(name, dl, Q):
    c = DONORS[name]; sl = primary_layer(name, dl)
    hd = c['hidden'] // c['qh'] if name != 'falcon' else 256
    if name == 'llama': hd = 64
    sub = hd // 64
    out = {}
    raw_q = d45.module_matrix(name, sl, 'q') @ Q
    q = raw_q.reshape(c['qh'], sub, 64, H).reshape(c['qh'] * sub, 64, H)
    out['q'] = q[matches[(dl, 'qhead')][name]].reshape(896, H)
    for kind in ('k', 'v'):
        raw = d45.module_matrix(name, sl, kind) @ Q
        A = raw.reshape(c['kvh'], sub, 64, H).reshape(c['kvh'] * sub, 64, H)
        out[kind] = A[matches[(dl, 'kvhead')][name]].reshape(128, H)
    raw_o = Q.T @ d45.module_matrix(name, sl, 'o')
    o = raw_o.reshape(H, c['qh'], sub, 64).reshape(H, c['qh'] * sub, 64)
    out['o'] = o[:, matches[(dl, 'qhead')][name]].reshape(H, 896)
    for kind in ('gate', 'up'):
        raw = d45.module_matrix(name, sl, kind) @ Q
        out[kind] = raw[matches[(dl, 'neuron')][name]]
    raw_d = Q.T @ d45.module_matrix(name, sl, 'down')
    out['down'] = raw_d[:, matches[(dl, 'neuron')][name]]
    return {k: (v / (rms(v) + 1e-12)).astype(np.float32) for k, v in out.items()}
def loo_cos(contribs):
    per = {n: {} for n in DONORS}
    for dl in PILOT:
        for kind in KINDS:
            for n in DONORS:
                cons = np.mean([contribs[(o, dl)][kind] for o in DONORS if o != n], axis=0)
                per[n][f'dl{dl}:{kind}'] = cos_flat(contribs[(n, dl)][kind], cons)
    means = {n: float(np.mean(list(per[n].values()))) for n in DONORS}
    return per, means
def gram_offdiag(contribs):
    per = {n: {} for n in DONORS}
    grams = {}
    for dl in PILOT:
        for kind in KINDS:
            for n in DONORS:
                A = contribs[(n, dl)][kind].astype(np.float64)
                G = A.T @ A if kind in ('q', 'k', 'v', 'gate', 'up') else A @ A.T
                np.fill_diagonal(G, 0.0)
                grams[(n, dl, kind)] = (G / np.linalg.norm(G)).astype(np.float32)
            for n in DONORS:
                vals = [float((grams[(n, dl, kind)].astype(np.float64) *
                                grams[(o, dl, kind)].astype(np.float64)).sum())
                        for o in DONORS if o != n]
                per[n][f'dl{dl}:{kind}'] = float(np.mean(vals))
            for n in DONORS: del grams[(n, dl, kind)]
    means = {n: float(np.mean(list(per[n].values()))) for n in DONORS}
    return per, means

contribs_act = {}; contribs_ctrl = {}
for dl in PILOT:
    for n in DONORS:
        contribs_act[(n, dl)] = contribution(n, dl, Q_act[(n, dl)])
        contribs_ctrl[(n, dl)] = contribution(n, dl, bases_embed[n])
        log('contrib', n, 'dest', dl)
cos_per, cos_mean = loo_cos(contribs_act)
ctrl_per, ctrl_mean = loo_cos(contribs_ctrl)
gram_per, gram_mean = gram_offdiag(contribs_act)
log('LOO cos_post mean', cos_mean)
log('control embed-basis cos mean', ctrl_mean)
log('Gram offdiag mean', gram_mean)
log('heldout embed', heldout, 'mean', heldout_mean)

gp_ok = (all(cos_mean[n] >= 0.10 for n in DONORS)
         and all(gram_mean[n] >= 0.05 for n in DONORS)
         and heldout_mean >= 0.25)
pilot = dict(config_sha256=canon, calibration_sha256=cal_hash, sanity_ce=sanity,
    pilot_dest_layers=PILOT,
    primary_source_layers={n: {str(dl): primary_layer(n, dl) for dl in PILOT} for n in DONORS},
    loo_cos_post_per=cos_per, loo_cos_post_mean=cos_mean,
    control_embed_basis_cos_per=ctrl_per, control_embed_basis_cos_mean=ctrl_mean,
    gram_offdiag_per=gram_per, gram_offdiag_mean=gram_mean,
    heldout_embed_cos=heldout, heldout_embed_cos_mean=heldout_mean,
    unmatched_to_residual_seats=unmatched,
    method='primary source layer per dest layer; activation Procrustes residual->LOO embed-consensus; '
           'global Hungarian activation-correlation matching pass1 proto + pass2 LOO proto; '
           'split-to-64 subheads no RoPE-half averaging; ternary-native donor matrices; unit-RMS kinds',
    gp_pass=bool(gp_ok))
(OUT / 'pilot_alignment.json').write_text(json.dumps(pilot, indent=2))
gate('GP_pilot_alignment', gp_ok, loo_cos_post_mean=cos_mean, gram_offdiag_mean=gram_mean,
     heldout_embed_cos=heldout, heldout_embed_cos_mean=heldout_mean,
     control_embed_basis_cos_mean=ctrl_mean, sanity_ce=sanity)
summary = [
    '# 5b3c36a5 alignment pilot — ' + ('PASS' if gp_ok else 'FAIL, STOP before full build'), '',
    f'Config canonical SHA256 {canon}',
    f'Calibration SHA256 {cal_hash} (1024 shared-token positions, 8x128, disjoint from CE eval)', '',
    'Donor forward sanity CE (natural/shared): ' + '; '.join(
        f"{n} {sanity[n]['natural_ce']} / {sanity[n]['shared_ce']}" for n in DONORS), '',
    'LOO cos_post mean per donor (gate >=0.10): ' + '; '.join(f'{n} {cos_mean[n]}' for n in DONORS),
    'Gram off-diag mean per donor (gate >=0.05): ' + '; '.join(f'{n} {gram_mean[n]}' for n in DONORS),
    'Held-out shared-token embed per-row cos (gate mean >=0.25): ' +
    '; '.join(f'{n} {heldout[n]}' for n in DONORS) + f'; mean {heldout_mean}',
    'Control embed-basis cos mean: ' + '; '.join(f'{n} {ctrl_mean[n]}' for n in DONORS), '',
    'Per layer/kind LOO cos_post:',
]
for n in DONORS:
    summary.append(f'- {n}: ' + '; '.join(f'{k} {v}' for k, v in cos_per[n].items()))
summary += ['', 'Per layer/kind Gram off-diag:']
for n in DONORS:
    summary.append(f'- {n}: ' + '; '.join(f'{k} {v}' for k, v in gram_per[n].items()))
if not gp_ok:
    summary += ['', 'GP FAIL = STOP verbatim, no assembly, no full build, no silent fallback.',
                'Proper-merge claim withheld, core bind blocked.',
                'Next lever needs new exact hash (candidate per config honest_limits: seat-partition copy).']
(OUT / 'summary.md').write_text('\n'.join(summary) + '\n')
log('PILOT DONE', 'PASS' if gp_ok else 'FAIL')
