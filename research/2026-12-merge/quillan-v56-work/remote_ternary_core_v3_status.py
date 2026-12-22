import json,pathlib,subprocess,hashlib
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
p=W/'union-mini-ternary-core-v3.jsonl'
if not p.exists():
    print('no v3 ledger yet')
else:
    objs=[]
    for line in p.read_text(errors='ignore').splitlines():
        try:objs.append(json.loads(line))
        except Exception:pass
    print('ledger_objs',len(objs),'bytes',p.stat().st_size)
    for o in objs:
        if o.get('phase') in ('stage0_verify','gate0_arm','gate0_winner','pooled_baselines_locked','gate0','gate0_only_done','kd_off','core_movement_assertion','KILL','final_gate','saved_bound'):
            print('EVENT',json.dumps(o,default=str)[:1600])
    for probe in [o for o in objs if o.get('phase')=='probe'][-3:]:
        loop=probe.get('looping_by_prompt') or {};uloop=probe.get('looping_union_by_prompt') or {}
        keys=['stage','step','label','ce_pull_entropy','like_held_ce','like_anchor_ce','union_held_ce','union_anchor_ce','gen_pull_entropy','ce_pull_drop','gen_pull_drop','trit_flip_frac','trit_flips','core_delta_norm','core_delta_nonzero','core_delta_total','core_ln_delta_max','core_bias_delta_rms_max','lora_fnorm_max','ternary_ok','ternary_tensors','ternary_params','ternary_zero_frac','act_int8_forwards','sec']
        d={k:probe.get(k) for k in keys if k in probe};d['looping_mini']=f"{sum(bool(v) for v in loop.values())}/{len(loop)}"
        if uloop:d['looping_union']=f"{sum(bool(v) for v in uloop.values())}/{len(uloop)}"
        print('PROBE',json.dumps(d,default=str))
    for o in [o for o in objs if o.get('phase')=='ood_probe'][-3:]:
        print('OOD',json.dumps({k:o.get(k) for k in ['step','accuracy_pct','correct','scored','nonlooping','total']},default=str))
    trains=[o for o in objs if o.get('phase')=='train']
    if trains:print('TRAIN',json.dumps(trains[-1],default=str))
    for o in [o for o in objs if o.get('phase')=='trainable_checkpoint'][-5:]:
        print('CKPT_EVENT',json.dumps(o,default=str)[:800])
for ck in sorted(W.glob('union-mini-ternary-core-v3-trainable-stageA-step*.safetensors')):
    print('CKPT',ck.name,ck.stat().st_size,hashlib.sha256(ck.read_bytes()).hexdigest())
print(subprocess.run(['bash','-c','date -u +%Y-%m-%dT%H:%M:%SZ; ps aux|grep union_mini_ternary|grep -v grep; free -h; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; tail -3 /content/ternary_core_v3.log 2>/dev/null'],capture_output=True,text=True).stdout)
