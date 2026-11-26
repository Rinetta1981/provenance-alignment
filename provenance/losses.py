"""Selective Sociopragmatic Invariance (SSI): experimental, not validated."""
import torch
import torch.nn.functional as F


def alignment_loss(logits_a, logits_b, labels, weight=0.5):
    """Cross entropy plus symmetric Jensen-Shannon divergence between paired outputs."""
    task = (F.cross_entropy(logits_a, labels) + F.cross_entropy(logits_b, labels)) / 2
    p = F.softmax(logits_a.float(), dim=-1)
    q = F.softmax(logits_b.float(), dim=-1)
    m = ((p + q) / 2).clamp_min(1e-8)
    inv = (F.kl_div(m.log(), p, reduction="batchmean") +
           F.kl_div(m.log(), q, reduction="batchmean")) / 2
    return task + weight * inv
