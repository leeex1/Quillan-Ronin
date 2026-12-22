import os, subprocess, sys
os.makedirs('/content/chunks25', exist_ok=True)
os.makedirs('/content/data_chunks', exist_ok=True)
os.makedirs('/content/work', exist_ok=True)
print("mkdir ok")
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    print("torch check failed", e)
