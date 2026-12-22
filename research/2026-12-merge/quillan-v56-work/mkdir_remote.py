import os
for d in ["/content/work","/content/abc_sub4","/content/data_v2_sub"]:
    os.makedirs(d, exist_ok=True)
print("MKDIR_OK")
