import pathlib,subprocess
log=pathlib.Path('/content/ternary_v2.log')
print(log.read_text()[-6000:] if log.exists() else 'no log')
print(subprocess.run(['bash','-c','ps aux | grep union_mini_ternary_v2 | grep -v grep; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv'],capture_output=True,text=True).stdout)
