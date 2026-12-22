import subprocess,os,pathlib,sys,shutil,hashlib,json
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
for src,dst in [('/content/union-mini-ternary-core-v3-config-2026-12-21.json',W/'union-mini-ternary-core-v3-config-2026-12-21.json'),('/content/union_mini_ternary_core_v3_exec_run.py',W/'union_mini_ternary_core_v3_exec_run.py')]:
    if pathlib.Path(src).exists(): shutil.copy(src,dst)
for p,exp in [(W/'union-mini-ternary-core-v3-config-2026-12-21.json','ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1'),(W/'union_mini_ternary_core_v3_exec_run.py','d458ac5b162dcdd9534bdcd567b2490ffdcd8fd2f593b197c689fb3a6aaa4e60'),(W/'bitlinear_ternary_v2_lib.py','45d24bc9698d108d3e9b38360380960a434d76337ab48f9594c3a0fa719a2c54')]:
    h=hashlib.sha256(p.read_bytes()).hexdigest(); print(p.name,h,flush=True); assert h==exp,(p,h,exp)
env=dict(os.environ);env['HOME']='/content/home';env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
# START_BRANCH/GATE0_ONLY/BOUND_CKPT/BOUND_SHA256/RESUME_* passed through colab exec --env
print('launch env',{k:env.get(k) for k in ('START_BRANCH','GATE0_ONLY','BOUND_CKPT','RESUME_CKPT','RESUME_STEP')},flush=True)
with open('/content/ternary_core_v3.log','a') as f:
    p=subprocess.Popen([sys.executable,str(W/'union_mini_ternary_core_v3_exec_run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('v3 pid',p.pid,flush=True)
