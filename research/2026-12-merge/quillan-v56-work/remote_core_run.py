import subprocess,os,hashlib,pathlib
def sh(c):
 r=subprocess.run(c,shell=True,capture_output=True,text=True);print(c);print(r.stdout[-2000:]);print(r.stderr[-2000:]);return r
sh("cat /content/chunks_core2/part-* > /content/corebundle.tar.zst && ls -lh /content/corebundle.tar.zst")
print("bundle sha",hashlib.sha256(pathlib.Path('/content/corebundle.tar.zst').read_bytes()).hexdigest())
sh("mkdir -p /content/home/workspace && tar --zstd -xf /content/corebundle.tar.zst -C /content/home/workspace && ls /content/home/workspace/quillan-v56-work | head")
cfg=pathlib.Path('/content/home/workspace/quillan-v56-work/union-core-complete-unfreeze-config-2026-12-20.json')
print("config sha",hashlib.sha256(cfg.read_bytes()).hexdigest())
sh("pip install -q safetensors tokenizers 2>&1 | tail -2")
env=dict(os.environ);env['HOME']='/content/home'
with open('/content/core_run.log','w') as f:
 r=subprocess.run(['python3','/content/home/workspace/quillan-v56-work/union_core_complete_unfreeze_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env)
print("runner exit",r.returncode)
print(pathlib.Path('/content/core_run.log').read_text()[-3000:])
