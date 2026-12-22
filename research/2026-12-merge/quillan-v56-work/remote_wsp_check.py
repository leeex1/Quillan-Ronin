import pathlib,subprocess,os
p=pathlib.Path('/content/wsp_run.log')
print('log exists',p.exists(), p.stat().st_size if p.exists() else 0)
if p.exists(): print(p.read_text()[-4000:])
print(subprocess.run(['bash','-c','ps aux | grep union_wsp | grep -v grep'],capture_output=True,text=True).stdout)
led=pathlib.Path('/content/home/workspace/quillan-v56-work/union-wsp-antiloop-gpu.jsonl')
print('ledger',led.exists(), led.stat().st_size if led.exists() else 0)
b=pathlib.Path('/content/home/workspace/quillan-v56-work/donors/quillan_mini_union273648_wsp_antiloop_bound.safetensors')
print('bound',b.exists(), b.stat().st_size if b.exists() else 0)
