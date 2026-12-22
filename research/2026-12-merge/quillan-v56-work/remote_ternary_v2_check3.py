import pathlib,re,subprocess
log=pathlib.Path('/content/ternary_v2.log').read_text(errors='ignore')
for pat in [r'\{"phase": "train".*',r'\{"phase": "probe", "stage": "ternaryA".{0,320}',r'\{"phase": "ood_probe", "step": (?!0).{0,160}',r'\{"phase": "KILL".*',r'\{"phase": "final_gate".{0,400}',r'DONE PASS']:
 ms=re.findall(pat,log)
 if ms:print(ms[-1][:420])
print(subprocess.run(['bash','-c','ps aux|grep union_mini_ternary_v2|grep -v grep|cut -c1-90; nvidia-smi --query-gpu=memory.used --format=csv,noheader'],capture_output=True,text=True).stdout)
