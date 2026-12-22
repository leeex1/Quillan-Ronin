import os,subprocess
os.makedirs('/content/chunks_sft',exist_ok=True)
print(subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True).stdout)
import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
