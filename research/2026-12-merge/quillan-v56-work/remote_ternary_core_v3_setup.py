import subprocess,os,hashlib,pathlib,sys,glob,shutil
os.makedirs('/content/chunks_t2',exist_ok=True)
print(subprocess.run(['bash','-c','nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -h; df -h /content | tail -1'],capture_output=True,text=True).stdout,flush=True)
import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',flush=True)
subprocess.run([sys.executable,'-m','pip','install','-q','zstandard','safetensors','tokenizers'],check=True)
parts=sorted(glob.glob('/content/chunks_t2/part-*'))
print('parts',len(parts),flush=True);assert len(parts)==47,len(parts)
h=hashlib.sha256()
for p in parts:h.update(pathlib.Path(p).read_bytes())
print('bundle sha',h.hexdigest(),flush=True)
assert h.hexdigest()=='2cc021335f75cf80c4d6fe2ab108934caa2b31bbeb901a4984a69253fc2c29a7'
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
expected={
 'union-mini-ternary-core-v3-config-2026-12-21.json':'ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1',
 'union_mini_ternary_core_v3_exec_run.py':'d458ac5b162dcdd9534bdcd567b2490ffdcd8fd2f593b197c689fb3a6aaa4e60',
 'bitlinear_ternary_v2_lib.py':'45d24bc9698d108d3e9b38360380960a434d76337ab48f9594c3a0fa719a2c54',
}
for src,exp in expected.items():
    if pathlib.Path('/content/'+src).exists():shutil.copy('/content/'+src,W/src)
    hh=hashlib.sha256((W/src).read_bytes()).hexdigest();print(src,hh,flush=True);assert hh==exp,(src,hh,exp)
for src in ['test_bitlinear_ternary_v2_lib.py','union_mini_core_sft_v2_lib.py']:
    if pathlib.Path('/content/'+src).exists():shutil.copy('/content/'+src,W/src)
    print(src,hashlib.sha256((W/src).read_bytes()).hexdigest(),flush=True)
env=dict(os.environ);env['HOME']='/content/home'
r=subprocess.run([sys.executable,str(W/'test_bitlinear_ternary_v2_lib.py')],capture_output=True,text=True,env=env)
print('tiny test rc',r.returncode);print(r.stdout[-1000:]);print(r.stderr[-1000:],flush=True);assert r.returncode==0
print('SETUP PASS',flush=True)
