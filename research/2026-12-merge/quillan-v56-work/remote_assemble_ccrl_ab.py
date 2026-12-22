import glob, os, subprocess
def cat(parts, out):
    with open(out,'wb') as o:
        for p in sorted(parts):
            with open(p,'rb') as f:
                while True:
                    b=f.read(1<<20)
                    if not b: break
                    o.write(b)
    print(out, os.path.getsize(out), "parts", len(parts))
cat(glob.glob('/content/chunks25/part-*'), '/content/mini_ckpt.tar')
cat(glob.glob('/content/data_chunks/part-*'), '/content/samurai_clean_reasoning_v1.jsonl')
os.makedirs('/content/mini_ckpt', exist_ok=True)
subprocess.run(['tar','-xf','/content/mini_ckpt.tar','-C','/content/mini_ckpt'],check=True)
subprocess.run(['tar','-xzf','/content/quillan-build.tgz','-C','/content'],check=True)
for root,dirs,files in os.walk('/content/mini_ckpt'):
    print(root, len(files), files[:5])
    if root.count('/')>4: dirs[:]=[]
print("src", os.path.isdir('/content/src'), "training", os.path.isdir('/content/training'))
print("probe-every in runner:", 'probe-every-steps' in open('/content/training/colab_runner.py').read())
