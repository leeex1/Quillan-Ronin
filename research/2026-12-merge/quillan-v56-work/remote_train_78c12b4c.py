import subprocess, sys, os
env = dict(os.environ, PYTHONPATH='/content/src',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
cmd = [sys.executable, 'training/colab_runner.py', '--train-segment',
       '--model', 'mini', '--lane', 'wsp+gradient',
       '--run-id', 'v56-mini-probe-allpapers',
       '--gradient-scope', 'backbone_no_wte',
       '--gradient-lr-peak', '1e-5',
       '--micro-batch', '2', '--grad-accum', '16',
       '--gpu-class', 'L4', '--ccrl-weight', '0.01',
       '--checkpoint-every-steps', '25', '--max-steps', '20',
       '--approval', '/content/approval.json',
       '--checkpoint-dir', '/content/mini_ckpt/mini_ckpt',
       '--data-path', '/content/samurai_clean_reasoning_v1.jsonl',
       '--workdir', '/content/work', '--skip-probe']
print('CMD', ' '.join(cmd), flush=True)
with open('/content/train_probe_78c12b4c_remote.log', 'w') as log:
    p = subprocess.Popen(cmd, cwd='/content', env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
        log.write(line); log.flush()
    p.wait()
print('EXIT', p.returncode, flush=True)
