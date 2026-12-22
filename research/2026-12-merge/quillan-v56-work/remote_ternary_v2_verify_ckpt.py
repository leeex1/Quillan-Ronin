from safetensors.torch import load_file
import pathlib,hashlib,sys
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
for step in (400,425):
 p=W/f'union-mini-ternary-v2-trainable-stageA-step{step}.safetensors'
 sd=load_file(str(p))
 print(step,'bytes',p.stat().st_size,'sha256',hashlib.sha256(p.read_bytes()).hexdigest(),'tensors',len(sd),'params',sum(v.numel() for v in sd.values()))
 del sd
