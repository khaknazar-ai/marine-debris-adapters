"""Formulas tried in the short screening: overlap losses for the debris class and a sparse replacement for softmax."""
import torch
import torch.nn.functional as F


def dice(p, y, w):
    """1 - Dice of debris over all labelled pixels of the batch. p: debris probability, y: is debris, w: weight or 0."""
    return 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)


def lovasz(p, y, w):
    """Lovasz hinge-free surrogate of debris IoU (Berman et al. 2018). Pixels with weight 0 are left out."""
    p, y = p[w > 0], y[w > 0].float()
    err, order = (y - p).abs().sort(descending=True)
    y = y[order]
    inter, union = y.sum() - y.cumsum(0), y.sum() + (1 - y).cumsum(0)
    jac = 1 - inter / union.clamp(min=1)
    return (err * torch.cat([jac[:1], jac[1:] - jac[:-1]])).sum()


def entmax15(z, dim):
    """Like softmax, but weak entries get exactly zero (1.5-entmax, Peters et al. 2019)."""
    z = z / 2
    s = z.sort(dim=dim, descending=True).values
    n = s.shape[dim]
    k = torch.arange(1, n + 1, device=z.device, dtype=z.dtype).view([-1 if d == dim % z.dim() else 1 for d in range(z.dim())])
    mean = s.cumsum(dim) / k
    var = (s ** 2).cumsum(dim) - k * mean ** 2
    tau = mean - ((1 - var) / k).clamp(min=1e-9).sqrt()
    size = (tau <= s).sum(dim, keepdim=True).clamp(min=1)
    return (z - tau.gather(dim, size - 1)).clamp(min=0) ** 2
