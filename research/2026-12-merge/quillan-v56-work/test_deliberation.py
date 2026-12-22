import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home()/"workspace/quillan-build/src"))
import torch
from quillan_handwritten_deliberation import *
torch.manual_seed(0)
pull = torch.softmax(torch.randn(16,34),-1)
# 1 membership multi-cluster
M=membership_matrix(34); assert M.shape==(34,9)
assert torch.allclose(M.sum(-1),torch.ones(34),atol=1e-6)
assert (M>0).sum(-1).min()>=5, "multi-bucket"
assert bucket_shares(pull).shape==(16,9)
p1=bucket_consensus_pull(pull,0.5,2); assert torch.allclose(p1.sum(-1),torch.ones(16),atol=1e-5)
assert not torch.allclose(p1,pull)
assert torch.allclose(bucket_consensus_pull(pull,0.0),pull,atol=1e-6)
# 2 waves
assert [wave_of_layer(l,24) for l in (0,5,10,15,23)]==[0,1,2,3,4]
p2,info=wave_recursion_pull(pull,23,24); assert info["wave"]==5 and info["rounds_used"]<=4
assert 0<=float(qt_score(pull).mean())<=1
# 3 WoT
br=wot_branches(pull,30); assert br.shape==(30,16,34)
p3,info=wot_prune_combine(pull,30,10); assert len(info["kept"])==10
assert torch.allclose(p3.sum(-1),torch.ones(16),atol=1e-5)
# 4 gates
gs=gate_scores(pull); assert set(gs)==set(GATES)
p4,info=gate_checkpoint_pull(pull,threshold=0.99,damp=0.5); assert info["blocked"]
p4b,info=gate_checkpoint_pull(pull,threshold=0.0); assert not info["blocked"]
# 5 peer xval
e=torch.randn(34,16,32); p5,info=peer_cross_validation_pull(pull,e,0.5)
assert torch.allclose(p5.sum(-1),torch.ones(16),atol=1e-5) and info["agreement_mean"] is not None
# fail loud
for fn in (lambda: bucket_consensus_pull(pull,2.0),
           lambda: wave_of_layer(99,24),
           lambda: wot_prune_combine(pull,8,99),
           lambda: peer_cross_validation_pull(pull,torch.randn(3,3,3))):
    try: fn(); raise AssertionError("should fail")
    except ValueError: pass
# spec words
print("SPEC_WORDS",len(SPEC_WORDS)); assert len(SPEC_WORDS)<=200
print("ALL PASS")
