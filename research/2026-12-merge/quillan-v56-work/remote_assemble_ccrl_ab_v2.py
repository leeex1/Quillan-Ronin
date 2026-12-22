import glob, os, subprocess, hashlib
def cat(parts, out):
    with open(out,'wb') as o:
        for p in sorted(parts):
            with open(p,'rb') as f:
                while True:
                    b=f.read(1<<20)
                    if not b: break
                    o.write(b)
    print(out, os.path.getsize(out), "parts", len(parts), flush=True)
# tail = part-ah + part-as..part-by concatenated, in subchunks
cat(glob.glob('/content/subchunks_ccrl/part-*'), '/content/ccrl_tail.bin')
with open('/content/ccrl_tail.bin','rb') as f:
    ah = f.read(26214400)
    rest = f.read()
open('/content/chunks25/part-ah','wb').write(ah)
print("part-ah", len(ah), "rest", len(rest), flush=True)
parts = sorted(glob.glob('/content/chunks25/part-*'))
print("chunks25 count", len(parts), flush=True)
assert len(parts) == 18, parts
with open('/content/mini_ckpt.tar','wb') as o:
    for p in parts:
        if os.path.basename(p) <= 'part-ar':
            o.write(open(p,'rb').read())
    o.write(rest)
print("mini_ckpt.tar", os.path.getsize('/content/mini_ckpt.tar'), flush=True)
assert os.path.getsize('/content/mini_ckpt.tar') == 1321523200
cat(glob.glob('/content/data_v2_sub/part-*'), '/content/samurai_clean_reasoning_v2.jsonl')
h = hashlib.sha256(open('/content/samurai_clean_reasoning_v2.jsonl','rb').read()).hexdigest()
rows = sum(1 for _ in open('/content/samurai_clean_reasoning_v2.jsonl'))
print("v2 sha256", h, "rows", rows, flush=True)
assert h == "6f11e83cd90af13012854b91aa123b6d875cf61f3b8912b41068a7217c1156d6", h
assert rows == 25393, rows
os.makedirs('/content/mini_ckpt', exist_ok=True)
subprocess.run(['tar','-xf','/content/mini_ckpt.tar','-C','/content/mini_ckpt'],check=True)
subprocess.run(['tar','-xzf','/content/quillan-build.tgz','-C','/content'],check=True)
for root,dirs,files in os.walk('/content/mini_ckpt'):
    print(root, len(files), files[:5], flush=True)
    if root.count('/')>4: dirs[:]=[]
print("src", os.path.isdir('/content/src'), "training", os.path.isdir('/content/training'))
print("probe-every in runner:", 'probe-every-steps' in open('/content/training/colab_runner.py').read())
import torch
print("torch", torch.__version__, torch.cuda.get_device_name(0))
print("ASSEMBLE_OK")
