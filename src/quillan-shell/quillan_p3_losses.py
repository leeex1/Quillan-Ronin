"""P3 lane-B direct implementations: Proxy-KD (ID 3), Synthetic Persona (ID 22).
Pure-python, no torch dependency. Dense-pull binding untouched (harness/loss layer).
"""
import math, random, hashlib, json

def _softmax(xs, T=1.0):
    m = max(xs); ex = [math.exp((x-m)/T) for x in xs]; s = sum(ex)
    return [e/s for e in ex]

# ID 3 Proxy-KD: sample-weighted KL to proxy (teacher) logits + hard NLL.
# Weight per sample = proxy confidence on target class (declared, no invented T^2).
def proxy_kd_loss(student_logits, proxy_logits, targets, alpha=0.5, temperature=1.0):
    assert len(student_logits)==len(proxy_logits)==len(targets) and targets
    assert 0.0 <= alpha <= 1.0 and temperature > 0
    total_w = 0.0; kl_sum = 0.0; nll_sum = 0.0; weights = []
    for s_logits, p_logits, t in zip(student_logits, proxy_logits, targets):
        p = _softmax(p_logits, temperature); q = _softmax(s_logits, temperature)
        w = p[t]  # proxy agreement/confidence weight, in (0,1]
        weights.append(w)
        kl = sum(pi*math.log(max(pi,1e-12)/max(qi,1e-12)) for pi,qi in zip(p,q))
        kl_sum += w*kl; total_w += w
        nll_sum += -math.log(max(_softmax(s_logits)[t],1e-12))
    weighted_kl = kl_sum/total_w
    hard_nll = nll_sum/len(targets)
    return {"loss": alpha*weighted_kl + (1-alpha)*hard_nll,
            "weighted_kl": weighted_kl, "hard_nll": hard_nll, "weights": weights,
            "alpha": alpha, "temperature": temperature}

# ID 22 Synthetic Persona Pretraining: reflection-annotation data pipeline.
# No invented embedding/gate. Produces token-id examples with loss mask:
# only <assistant> span contributes; reflection span is context (masked).
ASSISTANT_OPEN = "<assistant>"; ASSISTANT_CLOSE = "</assistant>"
def persona_example(persona_text, reflection_text, assistant_text, vocab):
    def enc(text): return [vocab.setdefault(w, len(vocab)) for w in text.split()]
    persona_ids = enc(persona_text); refl_ids = enc(reflection_text)
    open_id = vocab.setdefault(ASSISTANT_OPEN, len(vocab))
    asst_ids = enc(assistant_text)
    close_id = vocab.setdefault(ASSISTANT_CLOSE, len(vocab))
    input_ids = persona_ids + refl_ids + [open_id] + asst_ids + [close_id]
    mask = [0]*(len(persona_ids)+len(refl_ids)+1) + [1]*len(asst_ids) + [0]
    assert len(input_ids)==len(mask) and sum(mask)==len(asst_ids)
    return {"input_ids": input_ids, "loss_mask": mask,
            "sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest()}

def continual_replay_mix(new_examples, replay_pool, replay_fraction=0.05, seed=20261216):
    """Deterministic 5% continual replay: returns shuffled mix, exact count."""
    assert 0.0 <= replay_fraction < 1.0
    n_replay = int(round(len(new_examples)*replay_fraction/(1-replay_fraction))) if replay_fraction else 0
    n_replay = min(n_replay, len(replay_pool))
    rng = random.Random(seed)
    replay = rng.sample(list(replay_pool), n_replay) if n_replay else []
    mix = list(new_examples) + replay; rng.shuffle(mix)
    return {"mix": mix, "n_new": len(new_examples), "n_replay": n_replay,
            "actual_fraction": n_replay/len(mix) if mix else 0.0}
