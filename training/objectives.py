"""P=detached hinted teacher, Q=student; natural logs, temperature one.

Inputs already use the identical legal-action mask and normalization. Finite
masked logits (-1e9) preserve the original reverse-KL arithmetic exactly.
"""

import math

import torch


def distillation_loss(log_q, log_p, divergence):
    log_p = log_p.detach()
    if divergence == "reverse_kl":
        return (log_q.exp() * (log_q - log_p)).sum()
    if divergence == "forward_kl":
        return (log_p.exp() * (log_p - log_q)).sum()
    if divergence == "jsd":
        log_m = torch.logaddexp(log_p, log_q) - math.log(2)
        # M depends on Q. Do not detach the mixture or change its temperature.
        return 0.5 * ((log_p.exp() * (log_p - log_m)).sum() + (log_q.exp() * (log_q - log_m)).sum())
    raise ValueError(divergence)


def forward_logp(model, batch, meta, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(batch).float()
    legal = torch.tensor([[True, True, True, meta["pending"]]], device=device)
    return torch.log_softmax(logits.masked_fill(~legal, -1e9), -1)[0]


def hard_loss(logp, meta):
    if meta["objective"] == "commit_binary":
        return -logp[2] if meta["target"] == 2 else -torch.logsumexp(logp[[0, 1, 3]], 0)
    assert meta["target"] != 3 or meta["pending"]
    return -logp[meta["target"]]
