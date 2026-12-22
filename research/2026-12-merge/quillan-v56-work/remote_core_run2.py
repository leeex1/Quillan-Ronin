import subprocess,os,hashlib,pathlib,sys
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'])
import zstandard, tarfile, io
data=pathlib.Path('/content/corebundle.tar.zst').read_bytes()
print("bundle sha",hashlib.sha256(data).hexdigest(),flush=True)
raw=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
print("tar bytes",len(raw),flush=True)
os.makedirs('/content/home/workspace',exist_ok=True)
tarfile.open(fileobj=io.BytesIO(raw)).extractall('/content/home/workspace')
cfg=pathlib.Path('/content/home/workspace/quillan-v56-work/union-core-complete-unfreeze-config-2026-12-20.json')
print("config sha",hashlib.sha256(cfg.read_bytes()).hexdigest(),flush=True)
env=dict(os.environ);env['HOME']='/content/home'
with open('/content/core_run.log','w') as f:
 r=subprocess.run([sys.executable,'/content/home/workspace/quillan-v56-work/union_core_complete_unfreeze_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env)
print("runner exit",r.returncode)
print(pathlib.Path('/content/core_run.log').read_text()[-4000:])
