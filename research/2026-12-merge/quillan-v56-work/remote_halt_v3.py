import subprocess,os,signal,time,pathlib,json,hashlib
print(subprocess.run(['bash','-c','date -u +%Y-%m-%dT%H:%M:%SZ; ps aux|grep union_mini_ternary_core_v3|grep -v grep; nvidia-smi --query-gpu=memory.used --format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)
# kill only v3 training process(es)
out=subprocess.run(['bash','-c',"pgrep -f union_mini_ternary_core_v3_exec_run.py"],capture_output=True,text=True).stdout.strip()
print('pids',out,flush=True)
for pid in [int(x) for x in out.split() if x.isdigit()]:
    try:os.kill(pid,signal.SIGTERM);print('SIGTERM',pid,flush=True)
    except ProcessLookupError:pass
time.sleep(5)
out=subprocess.run(['bash','-c',"pgrep -f union_mini_ternary_core_v3_exec_run.py || true"],capture_output=True,text=True).stdout.strip()
print('pids_after_term',out,flush=True)
for pid in [int(x) for x in out.split() if x.isdigit()]:
    try:os.kill(pid,signal.SIGKILL);print('SIGKILL',pid,flush=True)
    except ProcessLookupError:pass
time.sleep(2)
print(subprocess.run(['bash','-c','date -u +%Y-%m-%dT%H:%M:%SZ; ps aux|grep union_mini_ternary_core_v3|grep -v grep; nvidia-smi --query-gpu=memory.used --format=csv,noheader; tail -5 /content/ternary_core_v3.log'],capture_output=True,text=True).stdout,flush=True)
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
for ck in sorted(W.glob('union-mini-ternary-core-v3-trainable-stageA-step*.safetensors')):
    print('CKPT',ck.name,ck.stat().st_size,hashlib.sha256(ck.read_bytes()).hexdigest(),flush=True)
