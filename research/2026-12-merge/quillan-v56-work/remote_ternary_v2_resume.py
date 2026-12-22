import subprocess,os,pathlib,sys,shutil,hashlib,json
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
shutil.copy('/content/union_mini_ternary_v2_run.py',W/'union_mini_ternary_v2_run.py');shutil.copy('/content/bitlinear_ternary_v2_lib.py',W/'bitlinear_ternary_v2_lib.py')
print('runner sha',hashlib.sha256((W/'union_mini_ternary_v2_run.py').read_bytes()).hexdigest(),flush=True)
# append deviation note to ledger
with open(W/'union-mini-ternary-v2.jsonl','a') as f:
 f.write(json.dumps({"phase":"deviation_process_death_resume","note":"2026-12-21T15:14Z PID145888 disappeared after probe425, GPU empty, before ledger trainable_checkpoint step425 entry; checkpoint step425 file verified loadable 993767824 bytes 1974 tensors 496417486 params sha256 c41d34163a789ab48a97403f9b8414cdb44917e931a5357b21e9af575c6567db; resume step425, data order restarts declared, gate0/OOD already measured same approved fa4c0edf config, baselines ce3.1463 gen3.1721 ood0.0; batch1 accum8 same tokens/step mix cycle, bf16 logits chunk-float KD, expandable_segments, eval-only cached effective ternary weight; gates unchanged; no adoption/push/publish"})+"\n")
env=dict(os.environ);env['HOME']='/content/home'
env['RESUME_CKPT']=str(W/'union-mini-ternary-v2-trainable-stageA-step425.safetensors')
env['RESUME_STAGE']='A';env['RESUME_STEP']='425'
env['POOLED_BASELINES_JSON']=json.dumps({"ce":3.1463,"gen":3.1721})
env['OOD_BASE']='0.0'
env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
with open('/content/ternary_v2.log','a') as f:
 p=subprocess.Popen([sys.executable,str(W/'union_mini_ternary_v2_run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('resume pid',p.pid,flush=True)
