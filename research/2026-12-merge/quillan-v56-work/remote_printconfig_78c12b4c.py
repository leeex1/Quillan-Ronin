import subprocess, sys, os
env=dict(os.environ, PYTHONPATH='/content/src')
r=subprocess.run([sys.executable,'training/colab_runner.py','--print-config','--model','mini','--lane','wsp+gradient','--run-id','v56-mini-probe-allpapers','--gradient-scope','backbone_no_wte','--gradient-lr-peak','1e-5','--micro-batch','2','--grad-accum','16','--gpu-class','L4','--ccrl-weight','0.01','--checkpoint-every-steps','25'],cwd='/content',env=env,capture_output=True,text=True)
print(r.stdout[-3000:])
print("STDERR", r.stderr[-2000:])
print("EXIT", r.returncode)
