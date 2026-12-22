import subprocess, os
os.chdir("/content")
with open("/content/train_pivot_stack_remote.log","w") as f:
    p = subprocess.Popen(["python3","/content/remote_train_pivot_stack.py"], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
print("LAUNCHED_PID", p.pid, flush=True)
