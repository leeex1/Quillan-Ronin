"""IDs 161-162 Seed1.5-VL / Seed-Thinking-v1.5 (found in clone dossiers,
absent from 160-doc manifest). Direct mechanisms, dense-pull adapted:
161: vision-token budget allocator + MoE load-balance aux (dense, no top-k)
162: long-CoT RL reward shaping: length-aware GRPO advantage + reflection bonus
Dec23 module-only lane: 162 wired always-on into oni RL aux
(length_aware_advantage_torch + reflection_bonus on caller texts).
161 vision_token_budget has NO caller: no vision tower / image input
exists in the text-only model (declared-none with evidence, see
moduleonly report); dense_balance_aux likewise unwired (switch
balance [149] is the canonical balance term, never stacked)."""
import math
def vision_token_budget(n_patches, budget, saliency):
    """Allocate token budget proportional to saliency, all patches >=1 if budget allows."""
    assert len(saliency)==n_patches and budget>=n_patches
    s=[max(x,0.0) for x in saliency]; tot=sum(s) or 1.0
    alloc=[1+int((budget-n_patches)*x/tot) for x in s]
    while sum(alloc)>budget:
        i=max(range(n_patches),key=lambda j:alloc[j]); alloc[i]-=1
    while sum(alloc)<budget:
        i=max(range(n_patches),key=lambda j:s[j]); alloc[i]+=1
    return alloc
def dense_balance_aux(pull):  # pull: list per expert mean weight, dense all-34
    n=len(pull); mean=sum(pull)/n
    return sum((p-mean)**2 for p in pull)/n  # 0 iff uniform, grad pushes uniform
def length_aware_advantage(rewards, lengths, lam=0.001):
    """GRPO group advantage minus length penalty (Seed-Thinking long-CoT control)."""
    m=sum(rewards)/len(rewards); sd=(sum((r-m)**2 for r in rewards)/len(rewards))**0.5 or 1.0
    return [(r-m)/sd - lam*l for r,l in zip(rewards,lengths)]
def reflection_bonus(text, markers=("wait","alternatively","check","reconsider")):
    t=text.lower(); return min(sum(t.count(m) for m in markers),5)/5.0


def length_aware_advantage_torch(rewards, lengths, lam=0.001):
    """[162] Tensor form, centered length penalty (declared):
    adv = z(reward) - lam*(length - mean(length)). Equal lengths give
    exact group-relative advantage; longer-than-mean completions are
    penalized, shorter rewarded. Raw module form above subtracts
    lam*length uncentered; centering removes the constant shift that
    would otherwise move GRPO/DAPO/DGPO at equal lengths."""
    import torch
    r = rewards.float().flatten()
    l = lengths.float().flatten().to(r.device)
    if r.shape != l.shape:
        raise ValueError(f"rewards {tuple(r.shape)} != lengths {tuple(l.shape)}")
    if r.numel() <= 1:
        return torch.zeros_like(r)
    sd = r.std(unbiased=False)
    z = (r - r.mean()) / sd if float(sd) > 1e-12 else torch.zeros_like(r)
    return z - float(lam) * (l - l.mean())
