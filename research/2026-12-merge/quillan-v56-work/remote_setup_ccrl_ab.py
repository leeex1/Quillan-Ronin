import os
for d in ('/content/chunks25','/content/data_chunks','/content/work'):
    os.makedirs(d, exist_ok=True)
print("mkdir ok")
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
