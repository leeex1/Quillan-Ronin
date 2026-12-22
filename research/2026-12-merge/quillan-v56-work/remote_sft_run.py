import subprocess,os,hashlib,pathlib,sys,glob
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'])
parts=sorted(glob.glob('/content/chunks_sft/part-a[a-g]'))+sorted(glob.glob('/content/chunks_sft2/rest-*'))
print('parts',len(parts),parts,flush=True)
data=b''.join(pathlib.Path(p).read_bytes() for p in parts)
print("bundle sha",hashlib.sha256(data).hexdigest(),len(data),flush=True)
assert hashlib.sha256(data).hexdigest()=="2cc021335f75cf80c4d6fe2ab108934caa2b31bbeb901a4984a69253fc2c29a7"
import zstandard,tarfile,io
raw=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
os.makedirs('/content/home/workspace',exist_ok=True)
tarfile.open(fileobj=io.BytesIO(raw)).extractall('/content/home/workspace')
cfg=pathlib.Path('/content/home/workspace/quillan-v56-work/union-mini-core-sft-config-2026-12-20.json')
h=hashlib.sha256(cfg.read_bytes()).hexdigest();print("config sha",h,flush=True)
assert h=="325d4900fd6f9009e71712878cdd15c5504737c8b0a5b087df38e70079e57893"
env=dict(os.environ);env['HOME']='/content/home';env['GATE0_ONLY']='1'
with open('/content/sft_gate0.log','w') as f:
    p=subprocess.Popen([sys.executable,'/content/home/workspace/quillan-v56-work/union_mini_core_sft_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print("gate0 pid",p.pid,flush=True)
