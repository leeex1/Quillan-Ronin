import json,pathlib
W=pathlib.Path('/content/home/workspace/quillan-v56-work')
objs=[json.loads(l) for l in (W/'union-mini-ternary-v2.jsonl').read_text(errors='ignore').splitlines() if l.strip().startswith('{')]
for o in objs:
 if o.get('phase') in ('gate0_arm','gate0_winner','pooled_baselines_locked','gate0'):
  print(json.dumps(o,default=str)[:1600])
for o in objs:
 if o.get('phase')=='probe' and o.get('step')==0:
  keys=['label','ce_pull_entropy','gen_pull_entropy','like_held_ce','like_anchor_ce','union_held_ce','union_anchor_ce','pull_rows','gen_pull_rows','sec']
  print('GATE0_PROBE',json.dumps({k:o.get(k) for k in keys},default=str))
