import subprocess,os,hashlib,pathlib,sys,glob
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'])
parts=sorted(glob.glob('/content/chunks_wsp/part-*'))
print('parts',len(parts),flush=True)
data=b''.join(pathlib.Path(p).read_bytes() for p in parts)
pathlib.Path('/content/wspbundle.tar.zst').write_bytes(data)
print("bundle sha",hashlib.sha256(data).hexdigest(),len(data),flush=True)
assert hashlib.sha256(data).hexdigest()=="be8037c3f553f694168024d387a15e6aa2965b945e34087578f6b7504247dc8e"
import zstandard,tarfile,io
raw=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
print("tar bytes",len(raw),flush=True)
os.makedirs('/content/home/workspace',exist_ok=True)
tarfile.open(fileobj=io.BytesIO(raw)).extractall('/content/home/workspace')
cfg=pathlib.Path('/content/home/workspace/quillan-v56-work/union-wsp-antiloop-vm-config-2026-12-20.json')
h=hashlib.sha256(cfg.read_bytes()).hexdigest()
print("config sha",h,flush=True)
assert h=="4dd15c0fed89206e3b345210852bdd3f3acd802d243dbe750d0f6ed6c1ce9ffd"
env=dict(os.environ);env['HOME']='/content/home'
# detached so CLI silence timeout cannot kill it
with open('/content/wsp_run.log','w') as f:
    p=subprocess.Popen([sys.executable,'/content/home/workspace/quillan-v56-work/union_wsp_antiloop_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print("runner pid",p.pid,flush=True)
