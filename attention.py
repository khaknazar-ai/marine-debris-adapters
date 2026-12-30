"""Other formulas inside the 12 pretrained blocks, and two ideas from satellite studies. Each starts equal to the pretrained model.

temp    every head learns how sharp its softmax is
sparse  every head learns a mix of softmax and 1.5-entmax (after Correia et al. 2019, Adaptively Sparse Transformers)
local   every head learns to prefer near cells (a distance bias, after LocAt, arXiv 2603.04892)
gated   a gate computed from the token scales each attention output (Qiu et al. 2025, arXiv 2505.06708)
dex     the three most diffuse heads subtract a learned part of their own output (Kong et al. 2025, arXiv 2505.16333)
middle  the head reads blocks 4, 8 and 12 instead of 12 alone (blocks compared in arXiv 2606.13896)
loop2   blocks 5-8 run again on their own output, as in looped transformers; a learned step size starts at zero
moe     four small experts beside every MLP; a router picks two of them for each cell (idea of Land-MoE and SpectralX, simplified)
adapter control for moe: one expert with about as many parameters and no router
freq    a learned filter over spatial frequencies after every block (Land-MoE, arXiv 2505.14088)
"""
import torch
from torch import nn
from losses import entmax15

FORMULAS = ['temp', 'sparse', 'local', 'gated', 'dex']
SATELLITE = ['middle', 'freq']
LOOPS = {'loop2': 2, 'loop3': 3}                          # blocks 5-8 run this many times with the same weights
EXPERTS = {'moe': (4, 8), 'adapter': (1, 34)}              # number of experts and their inner width
FAST = 10                                                 # scalars are stored divided by this, so they can move in short runs


class Attention(nn.Module):
    """Takes over the pretrained projections of a timm attention layer and changes the formula between them."""
    def __init__(self, old, kind):
        super().__init__()
        self.qkv, self.proj, self.heads, self.kind = old.qkv, old.proj, old.num_heads, kind
        d = old.head_dim
        if kind != 'gated':
            self.extra = nn.Parameter(torch.zeros(self.heads, d, d) if kind == 'dex' else torch.zeros(self.heads, 1, 1))
        if kind == 'gated':
            self.extra_gate = nn.Linear(old.qkv.in_features, self.heads * d)
            nn.init.zeros_(self.extra_gate.weight)
            nn.init.zeros_(self.extra_gate.bias)
        if kind == 'dex':
            self.extra_lambda = nn.Parameter(torch.zeros(()))
            self.register_buffer('chosen', torch.zeros(self.heads, 1, 1))
            self.register_buffer('progress', torch.zeros(()))
        if kind == 'local':
            a = torch.arange(14.) / 14
            p = torch.stack(torch.meshgrid(a, a, indexing='ij'), -1).reshape(-1, 2)
            dist = torch.zeros(197, 197)                    # the class token has no place in the image
            dist[1:, 1:] = ((p[:, None] - p[None]) ** 2).sum(-1)
            self.register_buffer('dist', dist)

    def forward(self, x, attn_mask=None, is_causal=False):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        z = (q @ k.transpose(-2, -1)).float() / q.shape[-1] ** 0.5
        s = None if self.kind == 'gated' else FAST * self.extra
        if self.kind == 'temp':
            z = z * s.exp()
        if self.kind == 'local':
            z = z - s * self.dist
        a = z.softmax(-1)
        if self.kind == 'sparse':
            a = a + s * (entmax15(z, -1) - a)
        y = a.to(v.dtype) @ v
        if self.kind == 'gated':
            y = y * (2 * self.extra_gate(x).sigmoid()).reshape(b, n, self.heads, -1).transpose(1, 2)
        if self.kind == 'dex':
            if self.training and not self.chosen.any():
                entropy = -(a.detach() * a.detach().clamp(min=1e-9).log()).sum(-1).mean((0, 2))
                self.chosen[entropy.topk(self.heads // 2).indices] = 1
            t = self.progress.clamp(max=1)
            lam = (1 - t) * t * 0.8 + t * FAST * self.extra_lambda
            y = y - lam * self.chosen * (y @ self.extra)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class Experts(nn.Module):
    """The pretrained MLP plus a mix of small experts. The experts start silent."""
    def __init__(self, mlp, experts, width, dim=384):
        super().__init__()
        self.mlp = mlp
        self.extra_down = nn.Parameter(torch.randn(experts, dim, width) * dim ** -0.5)
        self.extra_up = nn.Parameter(torch.zeros(experts, width, dim))
        self.extra_router = nn.Linear(dim, experts) if experts > 1 else None
        self.share = None                                  # weights of the last batch, to see who does what

    def forward(self, x):
        y = torch.einsum('bnd,edw->bnew', x, self.extra_down)
        y = torch.einsum('bnew,ewd->bned', nn.functional.gelu(y), self.extra_up)
        if self.extra_router is None:
            return self.mlp(x) + y[:, :, 0]
        z = self.extra_router(x).float()
        z = z.masked_fill(z < z.topk(2, -1).values[..., -1:], float('-inf')).softmax(-1)
        self.share = z.detach()
        return self.mlp(x) + (y * z[..., None].to(y.dtype)).sum(2)


class Frequencies(nn.Module):
    """Adds a filtered copy of the 14 x 14 token map; one filter shared by all blocks."""
    def __init__(self, dim=384):
        super().__init__()
        self.extra = nn.Parameter(torch.zeros(14, 8, dim, 2))

    def forward(self, t):
        z = t[:, 1:].float().reshape(-1, 14, 14, t.shape[-1])
        z = torch.fft.irfft2(torch.fft.rfft2(z, dim=(1, 2)) * torch.view_as_complex(self.extra), s=(14, 14), dim=(1, 2))
        return torch.cat([t[:, :1], t[:, 1:] + z.flatten(1, 2).to(t.dtype)], 1)


def adapt(net, kind):
    """Changes a Segmenter in place and returns it."""
    e = net.encoder
    if kind in FORMULAS:
        for block in e.blocks:
            block.attn = Attention(block.attn, kind)
        return net
    if kind in EXPERTS:
        for block in e.blocks:
            block.mlp = Experts(block.mlp, *EXPERTS[kind])
        return net
    if kind == 'middle':
        e.extra_norms = nn.ModuleList(nn.LayerNorm(384) for _ in range(2))
        net.tokens = nn.Conv2d(3 * 384, net.tokens.out_channels, 1)
    elif kind in LOOPS:
        e.extra_step = nn.Parameter(torch.zeros(LOOPS[kind] - 1, 1, 1, 384))      # one per extra pass and channel
    else:
        e.extra_filter = Frequencies()

    def forward_features(full):
        t, kept = e.norm_pre(e.patch_drop(e._pos_embed(e.patch_embed(full)))), []
        for i, block in enumerate(e.blocks):
            t = block(t)
            if kind == 'freq':
                t = e.extra_filter(t)
            elif kind in LOOPS:
                if i == 7:
                    for step in e.extra_step:
                        again = t
                        for b in e.blocks[4:8]:
                            again = b(again)
                        t = t + FAST * step * (again - t)
            elif i in (3, 7):
                kept.append(e.extra_norms[len(kept)](t))
        return torch.cat([*kept, e.norm(t)], -1)
    e.forward_features = forward_features
    return net


def set_progress(net, t):
    for m in net.modules():
        if isinstance(m, Attention) and m.kind == 'dex':
            m.progress.fill_(t)
