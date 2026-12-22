import os, json, hashlib, glob
for run in ("v56-mini-diag-ceonly", "v56-mini-diag-lowlr", "v56-mini-diag-gateopen-ceonly"):
    d = f"/content/work/runs/{run}"
    print("RUN", run, sorted(os.listdir(d)) if os.path.isdir(d) else "MISSING")
    if not os.path.isdir(d):
        continue
    for f in sorted(glob.glob(d + "/**", recursive=True)):
        if os.path.isfile(f):
            print(" ", f, os.path.getsize(f))
    for name in ("ledger.jsonl", "segment_report.json"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            print(f"---{run}/{name}---")
            print(open(p).read()[:8000])
    for ck in sorted(glob.glob(d + "/step-*/model.safetensors")):
        h = hashlib.sha256()
        with open(ck, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
                h.update(b)
        print("CKPT_SHA256", ck, h.hexdigest())
for f in ("/content/work/rebaseline_abc.json",):
    if os.path.exists(f):
        print("---", f, "---"); print(open(f).read()[:4000])
