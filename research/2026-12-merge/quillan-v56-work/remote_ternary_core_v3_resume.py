import subprocess,os,pathlib,sys,hashlib,json
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
for p,exp in [(W/'union-mini-ternary-core-v3-config-2026-12-21.json','ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1'),(W/'union_mini_ternary_core_v3_exec_run.py','d458ac5b162dcdd9534bdcd567b2490ffdcd8fd2f593b197c689fb3a6aaa4e60')]:
    h=hashlib.sha256(p.read_bytes()).hexdigest();print(p.name,h,flush=True);assert h==exp
step=int(os.environ['RESUME_STEP']);ckpt=os.environ['RESUME_CKPT']
print('resume ckpt sha',hashlib.sha256(pathlib.Path(ckpt).read_bytes()).hexdigest(),flush=True)
with open(W/'union-mini-ternary-core-v3.jsonl','a') as f:
    f.write(json.dumps({"phase":"deviation_process_death_resume","note":os.environ.get('RESUME_NOTE','process death resume'),"resume_step":step,"resume_ckpt":ckpt})+"\n")
env=dict(os.environ);env['HOME']='/content/home';env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True';env['RESUME_STAGE']='A'
with open('/content/ternary_core_v3.log','a') as f:
    p=subprocess.Popen([sys.executable,str(W/'union_mini_ternary_core_v3_exec_run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('v3 resume pid',p.pid,flush=True)
