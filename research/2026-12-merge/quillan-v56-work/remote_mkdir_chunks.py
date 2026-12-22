import os,subprocess
os.makedirs('/content/chunks_t2',exist_ok=True)
print(subprocess.run(['bash','-c','nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -h'],capture_output=True,text=True).stdout)
