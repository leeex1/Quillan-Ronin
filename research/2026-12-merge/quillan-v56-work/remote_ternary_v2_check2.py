import pathlib,subprocess,re
log=pathlib.Path('/content/ternary_v2.log').read_text(errors='ignore')
for pat in [r'\{"phase": "train".*',r'\{"phase": "probe", "stage": "ternaryA".{0,400}',r'\{"phase": "ood_probe", "step": (?!0).{0,200}',r'\{"phase": "KILL".*',r'\{"phase": "final_gate".*',r'KILL .*',r'DONE PASS',r'.*OutOfMemoryError.*',r'\{"phase": "trainable_checkpoint".*']:
 for m in re.findall(pat,log)[-3:]:print(m[:500])
print(subprocess.run(['bash','-c','ps aux|grep union_mini_ternary_v2|grep -v grep|cut -c1-100; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'],capture_output=True,text=True).stdout)
