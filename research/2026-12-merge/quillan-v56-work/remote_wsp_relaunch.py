import subprocess,os,sys,pathlib
env=dict(os.environ);env['HOME']='/content/home'
with open('/content/wsp_run.log','w') as f:
    p=subprocess.Popen([sys.executable,'/content/home/workspace/quillan-v56-work/union_wsp_antiloop_run.py'],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print("runner pid",p.pid)
