import pathlib,subprocess
p=pathlib.Path('/content/core_v2_run.log')
print('log exists',p.exists(), p.stat().st_size if p.exists() else 0)
if p.exists(): print(p.read_text()[-3000:])
print(subprocess.run(['bash','-c','ps aux | grep union_core | grep -v grep'],capture_output=True,text=True).stdout)
