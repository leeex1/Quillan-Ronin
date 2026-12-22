import os
for d in ["/content/work","/content/ckpt_big","/content/data_big"]:
    os.makedirs(d, exist_ok=True)
print("MKDIR_OK")
