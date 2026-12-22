import subprocess,os,pathlib,sys,shutil,hashlib,json
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
src=pathlib.Path('/content/union_mini_ternary_v2_exec_run.py')
if src.exists():shutil.copy(src,W/'union_mini_ternary_v2_exec_run.py')
p=W/'union_mini_ternary_v2_exec_run.py';h=hashlib.sha256(p.read_bytes()).hexdigest();print('exec runner sha',h,flush=True)
assert h=='a4c085393c6471f2926c7247b2eeef529ab1d5029b5b11e8c56e54695b3bf3a2',h
step=os.environ['RESUME_STEP'];ckpt=os.environ['RESUME_CKPT']
with open(W/'union-mini-ternary-v2.jsonl','a') as f:
    f.write(json.dumps({"phase":"deviation_resume_exec_runner","note":os.environ.get('RESUME_NOTE','resume with exec runner p0 fix'),"resume_step":int(step),"resume_ckpt":ckpt,"exec_runner_sha256":h})+"\n")
env=dict(os.environ);env['HOME']='/content/home';env['RESUME_STAGE']='A'
env['POOLED_BASELINES_JSON']=json.dumps({"ce":3.1463,"gen":3.1721})
env['GATE0_CE_JSON']=json.dumps({"like_held_ce":5.9148,"like_anchor_ce":5.5876,"union_held_ce":6.232,"union_anchor_ce":5.674})
env['OOD_BASE']='0.0';env['FLIPS_ALREADY_POSITIVE']='1';env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
with open('/content/ternary_v2.log','a') as f:
    p2=subprocess.Popen([sys.executable,str(p)],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('resume pid',p2.pid,flush=True)
