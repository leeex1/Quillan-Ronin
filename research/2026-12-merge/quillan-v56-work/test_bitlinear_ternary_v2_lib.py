"""CPU proof: forward weights exactly ternary, STE grad, shadow moves, export clean."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import torch
from bitlinear_ternary_v2_lib import BitLinearSTE, classify, ternary_weight

torch.manual_seed(0)
# conversion from bf16 base like union checkpoint
base = (torch.randn(64, 32) * 0.05).to(torch.bfloat16)
m = BitLinearSTE.from_bf16(base, bias=torch.randn(64).to(torch.bfloat16))
x = torch.randn(4, 32)
y = m(x)
assert y.shape == (4, 64)
# 1. effective forward weight EXACTLY ternary
a = m.audit_ternary(); print("audit", a)
assert a["ok"] and set(a["unique_ratio"]) <= {-1.0, 0.0, 1.0}
wq, gamma = ternary_weight(m.weight_shadow)
assert torch.all((wq == -gamma) | (wq == 0) | (wq == gamma))
# forward equals manual ternary+int8 computation (no shadow leak)
from bitlinear_ternary_v2_lib import quantize_activation_int8
y_manual = quantize_activation_int8(x.float()) @ wq.detach().T + m.bias.detach()
assert torch.allclose(y.detach(), y_manual, atol=1e-6), (y - y_manual).abs().max()
# 2. STE grad flows to shadow, shadow moves under optimizer, stays ternary
opt = torch.optim.SGD(m.parameters(), lr=1e-3)
before = m.weight_shadow.detach().clone()
for _ in range(10):
    opt.zero_grad(); loss = m(torch.randn(8, 32)).square().mean(); loss.backward()
    assert m.weight_shadow.grad is not None and m.weight_shadow.grad.abs().sum() > 0
    opt.step()
drift = float((m.weight_shadow.detach() - before).norm())
print("shadow drift after 10 steps", drift)
assert drift > 0 and m.audit_ternary()["ok"]
# 3. export: trits only, no float weight
e = m.export_packed()
assert e["trits"].dtype == torch.int8 and set(e["trits"].unique().tolist()) <= {-1, 0, 1}
recon = e["trits"].float() * e["gamma"]
assert torch.equal(recon, ternary_weight(m.weight_shadow)[0].detach())
# 4. classification sanity
assert classify("model.h.3.attn.c_attn.weight")[0] == "ternary"
assert classify("model.h.3.moe.c_fc.weight")[0] == "ternary"
assert classify("model.wte.weight")[0].startswith("exempt")
assert classify("model.h.3.moe.moe_gate.weight")[0].startswith("exempt")
assert classify("model.h.3.ln_1.weight")[0].startswith("exempt")
print("ALL PASS: forward ternary exact, STE grad, shadow moves, export trits-only")

# v2 per-row optimal gamma proof
def test_v2():
    torch.manual_seed(0)
    w=torch.randn(64,128)*torch.linspace(0.01,0.1,64).unsqueeze(1)
    m=BitLinearSTE.from_bf16(w.to(torch.bfloat16),torch.zeros(64),gamma_mode="per_row",gamma_scale=1.35,quantize_act=False,ste_leak=0.1)
    a=m.audit_ternary(); assert a["ok"] and a["unique_ratio"]==[-1.0,0.0,1.0],a
    x=torch.randn(3,128); y=m(x); assert torch.isfinite(y).all()
    y.sum().backward(); assert m.weight_shadow.grad is not None and float(m.weight_shadow.grad.abs().sum())>0
    # grad-dead check: leak gives grad outside clip
    dead=(m.weight_shadow.detach().abs()/(m.weight_shadow.detach().abs().mean(dim=-1,keepdim=True)*1.35)>1)
    assert float(m.weight_shadow.grad[dead].abs().sum())>0
    print("V2 per-row opt-gamma PASS",a)
if __name__=="__main__": test_v2()
