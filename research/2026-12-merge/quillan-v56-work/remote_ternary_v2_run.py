import subprocess,os,hashlib,pathlib,sys,glob,shutil
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'])
parts=sorted(glob.glob('/content/chunks_t2/part-*'))
print('parts',len(parts),flush=True)
h=hashlib.sha256()
for p in parts:h.update(pathlib.Path(p).read_bytes())
print('bundle sha',h.hexdigest(),flush=True)
assert h.hexdigest()=="2cc021335f75cf80c4d6fe2ab108934caa2b31bbeb901a4984a69253fc2c29a7"
# streaming extract: cat parts | zstd -d | tar -x
os.makedirs('/content/home/workspace',exist_ok=True)
import zstandard,tarfile
class Cat:
 def __init__(self,parts):self.parts=parts;self.i=0;self.f=open(parts[0],'rb')
 def read(self,n=-1):
  d=self.f.read(n)
  while not d and self.i+1<len(self.parts):
   self.i+=1;self.f=open(self.parts[self.i],'rb');d=self.f.read(n)
  return d
 def readable(self):return True
raw=zstandard.ZstdDecompressor().stream_reader(Cat(parts))
tarfile.open(fileobj=raw,mode='r|').extractall('/content/home/workspace')
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
for src in ['union_mini_ternary_v2_run.py','bitlinear_ternary_v2_lib.py','test_bitlinear_ternary_v2_lib.py','union-mini-ternary-v2-config-2026-12-20.json','union_mini_core_sft_v2_lib.py','spec-vs-code-checklist-2026-12-20.md']:
 shutil.copy('/content/'+src,W/src);print('copied',src,hashlib.sha256((W/src).read_bytes()).hexdigest()[:12],flush=True)
cfg=W/'union-mini-ternary-v2-config-2026-12-20.json'
h=hashlib.sha256(cfg.read_bytes()).hexdigest();print('config sha',h,flush=True)
assert h.startswith('fa4c0edf')
env=dict(os.environ);env['HOME']='/content/home'
# tiny dry verify first
r=subprocess.run([sys.executable,str(W/'test_bitlinear_ternary_v2_lib.py')],capture_output=True,text=True,env=env)
print(r.stdout[-500:],r.stderr[-500:],flush=True);assert r.returncode==0
with open('/content/ternary_v2.log','w') as f:
 p=subprocess.Popen([sys.executable,str(W/'union_mini_ternary_v2_run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('run pid',p.pid,flush=True)
