import os,subprocess
os.makedirs('/content/chunks_core',exist_ok=True)
print(subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True).stdout)
import torch;print(torch.__version__,torch.cuda.is_available())
