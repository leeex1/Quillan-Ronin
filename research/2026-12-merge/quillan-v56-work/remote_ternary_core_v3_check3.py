import pathlib,re,subprocess
log=pathlib.Path('/content/ternary_core_v3.log').read_text(errors='ignore') if pathlib.Path('/content/ternary_core_v3.log').exists() else ''
for pat in [r'\{"phase": "train".*',r'\{"phase": "probe", "stage": "ternaryA".{0,320}',r'\{"phase": "gate0_arm".*',r'\{"phase": "gate0",.*',r'\{"phase": "gate0_only_done".*',r'\{"phase": "ood_probe", "step": (?!0).{0,160}',r'\{"phase": "KILL".*',r'\{"phase": "final_gate".{0,400}',r'DONE PASS',r'GATE0_ONLY PASS',r'NameError.*',r'Traceback.*']:
 ms=re.findall(pat,log)
 if ms:print(ms[-1][:420])
print(subprocess.run(['bash','-c','ps aux|grep union_mini_ternary_core_v3|grep -v grep|cut -c1-110; nvidia-smi --query-gpu=memory.used --format=csv,noheader'],capture_output=True,text=True).stdout)
