import subprocess, sys, os, time
env = dict(os.environ, PYTHONPATH='/content/src')
cmd = [sys.executable, 'training/colab_runner.py', '--train-segment',
       '--model', 'mini', '--lane', 'wsp',
       '--run-id', 'v56-mini-wsp-t4-001', '--gpu-class', 'T4',
       '--micro-batch', '2', '--grad-accum', '16',
       '--checkpoint-every-steps', '10', '--max-steps', '20',
       '--max-minutes', '180', '--skip-probe',
       '--checkpoint-dir', '/content/mini_ckpt/mini_ckpt',
       '--data-path', '/content/samurai_clean_reasoning_v1.jsonl',
       '--workdir', '/content/work']
print('CMD', ' '.join(cmd), flush=True)
t0 = time.time()
r = subprocess.run(cmd, cwd='/content', env=env)
print('EXIT', r.returncode, 'wall_sec', round(time.time()-t0,1), flush=True)
