"""Shared pull-stats capture for ABC arms (baseline + in-run probes).
Method (declared, identical baseline and probes): eval mode, last block
output probs, 4 heldout batches micro2 seq512, rng seed 1234 for record
choice, make_batch rng 1000+bi. Entropy per token averaged over batches;
mean-pull averaged over batches."""
import math, random
import torch

def pull_stats(model, records, tok, R, device="cuda"):
    core = getattr(model, "model", model)
    captured = {}
    def block_hook(mod, inp, out):
        try:
            captured['probs'] = out[2].detach().float().cpu()
        except Exception as e:
            captured['probs_err'] = str(e)
    h = core.h[-1].register_forward_hook(block_hook)
    was_training = model.training
    model.eval()
    rows = []
    try:
        rng = random.Random(1234)
        with torch.no_grad():
            for bi in range(4):
                chunk = [records[rng.randrange(len(records))] for _ in range(2)]
                ids, labels = R.make_batch(chunk, tok, 512, device, random.Random(1000 + bi))
                captured.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(input_ids=ids, labels=labels)
                probs = captured.get('probs')
                if probs is None:
                    rows.append({"batch": bi, "error": captured.get('probs_err', 'no probs')})
                    continue
                p = probs.reshape(-1, probs.shape[-1])
                mean_pull = p.mean(dim=0)
                ent_tok = float((-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1)).mean())
                ent_mean = float((-(mean_pull.clamp_min(1e-12) * mean_pull.clamp_min(1e-12).log()).sum()))
                rows.append({"batch": bi, "entropy_per_token": ent_tok,
                             "eff_experts_per_token": math.exp(ent_tok),
                             "entropy_mean_pull": ent_mean,
                             "max_mean_pull": float(mean_pull.max()),
                             "max_mean_pull_expert": int(mean_pull.argmax()),
                             "mean_pull": [round(float(x), 5) for x in mean_pull]})
                del ids, labels
    finally:
        h.remove()
        if was_training:
            model.train()
        torch.cuda.empty_cache()
    ok = [r for r in rows if "entropy_per_token" in r]
    if not ok:
        return {"error": "no pull probs captured", "batches": rows}
    import statistics
    mean_pull_avg = [statistics.mean(r["mean_pull"][i] for r in ok) for i in range(len(ok[0]["mean_pull"]))]
    return {"entropy_per_token": statistics.mean(r["entropy_per_token"] for r in ok),
            "eff_experts_per_token": math.exp(statistics.mean(r["entropy_per_token"] for r in ok)),
            "entropy_mean_pull": statistics.mean(r["entropy_mean_pull"] for r in ok),
            "max_mean_pull": max(mean_pull_avg),
            "max_mean_pull_expert": int(max(range(len(mean_pull_avg)), key=lambda i: mean_pull_avg[i])),
            "mean_pull_avg": [round(x, 5) for x in mean_pull_avg],
            "batches": rows,
            "method": "eval mode, last-block probs, 4 heldout batches micro2 seq512, rng1234"}
