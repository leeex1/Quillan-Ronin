import subprocess, sys, os, json
RUN_ID="v56-mini-ccrl-ab-b-on"; EXPECTED="cd1fedc48c9990a4972b6efabb9fdbe4c817a22d67c907347364603c16027f0b"; CCRL="0.03"; APPROVAL="/content/approval-b.json"
env=dict(os.environ, PYTHONPATH='/content/src', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
base=[sys.executable,'training/colab_runner.py']
common=['--model','mini','--lane','gradient','--run-id',RUN_ID,
 '--gradient-scope','backbone_no_wte','--gradient-lr-peak','2e-6',
 '--micro-batch','2','--grad-accum','16','--gpu-class','L4',
 '--ccrl-weight',CCRL,'--ccrl-beta','0.01','--ccrl-lambda-vir','1.0','--ccrl-lambda-ice','1.0',
 '--checkpoint-every-steps','20','--probe-every-steps','5']
r=subprocess.run(base+['--print-config']+common,cwd='/content',env=env,capture_output=True,text=True)
print(r.stdout[-4000:]); print("STDERR",r.stderr[-1000:]); print("PRINT_EXIT",r.returncode,flush=True)
if EXPECTED not in r.stdout:
    print("HASH_MISMATCH_STOP expected",EXPECTED,flush=True); sys.exit(9)
print("HASH_MATCH",EXPECTED,flush=True)
cmd=base+['--train-segment']+common+['--max-steps','20','--approval',APPROVAL,
 '--checkpoint-dir','/content/mini_ckpt/mini_ckpt',
 '--data-path','/content/samurai_clean_reasoning_v2.jsonl',
 '--workdir','/content/work','--skip-probe']
print('CMD',' '.join(cmd),flush=True)
with open('/content/train_ccrl_ab_b_remote.log','w') as log:
    p=subprocess.Popen(cmd,cwd='/content',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in p.stdout:
        print(line,end='',flush=True); log.write(line); log.flush()
    p.wait()
print('EXIT',p.returncode,flush=True)
