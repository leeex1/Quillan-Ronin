import subprocess,os,hashlib,pathlib,sys,glob
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'])
parts=sorted(glob.glob('/content/chunks_core_v2/part-*'))
print('parts',len(parts),flush=True)
data=b''.join(pathlib.Path(p).read_bytes() for p in parts)
pathlib.Path('/content/corebundle_v2.tar.zst').write_bytes(data)
print("bundle sha",hashlib.sha256(data).hexdigest(),len(data),flush=True)
assert hashlib.sha256(data).hexdigest()=="c6e80558352c7a9e113e99c7193cfc89a8e4c5cb8c83b78edab6b22837dcc3a0"
import zstandard,tarfile,io
raw=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
print("tar bytes",len(raw),flush=True)
os.makedirs('/content/home/workspace',exist_ok=True)
tarfile.open(fileobj=io.BytesIO(raw)).extractall('/content/home/workspace')
cfg=pathlib.Path('/content/home/workspace/quillan-v56-work/union-core-complete-unfreeze-v2-config-2026-12-20.json')
h=hashlib.sha256(cfg.read_bytes()).hexdigest()
print("config sha",h,flush=True)
assert h=="41a4b647bc94ced46bc07147cab0d092e6a8089b218f524575d261e8008e0fed"
env=dict(os.environ);env['HOME']='/content/home'
with open('/content/core_v2_run.log','w') as f:
 r=subprocess.run([sys.executable,'/content/home/workspace/quillan-v56-work/union_core_complete_unfreeze_v2_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env)
print("runner exit",r.returncode,flush=True)
print(pathlib.Path('/content/core_v2_run.log').read_text()[-6000:])
