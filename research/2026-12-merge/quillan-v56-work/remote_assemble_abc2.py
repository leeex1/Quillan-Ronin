import glob, os, subprocess, hashlib
def cat(parts, out):
    with open(out, 'wb') as o:
        for p in sorted(parts):
            with open(p, 'rb') as f:
                while True:
                    b = f.read(1 << 20)
                    if not b: break
                    o.write(b)
    print(out, os.path.getsize(out), "parts", len(parts), flush=True)
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
parts = sorted(glob.glob('/content/abc_sub4/part-*'))
assert len(parts) == 316, len(parts)
cat(parts, '/content/mini_ckpt.tar')
assert os.path.getsize('/content/mini_ckpt.tar') == 1321523200
h = sha('/content/mini_ckpt.tar'); print("mini_ckpt.tar sha256", h, flush=True)
assert h == "a9bafd4fff178114836b8cf85303e7a73bf6c11af8b394ceda43e09451cf5158", h
dparts = sorted(glob.glob('/content/data_v2_sub/part-*'))
assert len(dparts) == 25, len(dparts)
cat(dparts, '/content/samurai_clean_reasoning_v2.jsonl')
h = sha('/content/samurai_clean_reasoning_v2.jsonl')
rows = sum(1 for _ in open('/content/samurai_clean_reasoning_v2.jsonl'))
print("v2 sha256", h, "rows", rows, flush=True)
assert h == "6f11e83cd90af13012854b91aa123b6d875cf61f3b8912b41068a7217c1156d6", h
assert rows == 25393, rows
os.makedirs('/content/mini_ckpt', exist_ok=True)
subprocess.run(['tar', '-xf', '/content/mini_ckpt.tar', '-C', '/content/mini_ckpt'], check=True)
subprocess.run(['tar', '-xzf', '/content/quillan-build.tgz', '-C', '/content'], check=True)
print("mini_ckpt/mini_ckpt exists", os.path.isdir('/content/mini_ckpt/mini_ckpt'),
      sorted(os.listdir('/content/mini_ckpt'))[:5], flush=True)
print("src", os.path.isdir('/content/src'), "training", os.path.isdir('/content/training'), flush=True)
print("handwritten gate", os.path.exists('/content/src/quillan_handwritten_gate.py'),
      "format", os.path.exists('/content/src/quillan_handwritten_format.py'), flush=True)
import torch
print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
print("ASSEMBLE_OK", flush=True)
