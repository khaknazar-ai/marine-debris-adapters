"""Sentinel-2 ViT-S with LoRA adapters in chosen blocks, a small shared head, and two models without the encoder."""
import timm
import torch
import torch.nn.functional as F
from torch import nn
from losses import entmax15

# MARIDA has 11 of the 13 Sentinel-2 bands. Bands 9 and 10 are missing and stay zero.
BAND_POSITIONS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
# name -> (blocks with adapters, rank). Every variant has the same number of adapter parameters.
LORA = {'lora_first4': (range(0, 4), 12), 'lora_middle4': (range(4, 8), 12), 'lora_last4': (range(8, 12), 12),
        'lora_all12': (range(12), 4)}
METHODS = ['pixel_head', 'unet', 'frozen', *LORA, 'full']
# Second round: a larger adapter, and full fine-tuning with a third source of features, the spectral indices.
LARGER = {'lora_all12_r16': (range(12), 16)}
FUSION = ['full_indices_mix', 'full_indices_attention']
SPARSE = ['full_indices_entmax']
# Also shows the index branch each band minus its median over the 640 m window, i.e. the pixel without its water background.
BACKGROUND = ['full_indices_background']
ROUND2 = [*LARGER, *FUSION]
# Third round: the model predicts where not to look. The map damps attention, or attention and the debris score.
# The control learns the same map with the same loss but never uses it, so it shows what the extra loss does by itself.
VETO = ['full_veto_attention', 'full_veto_both', 'full_veto_unused']


class LoRA(nn.Module):
    """Frozen linear layer plus a trainable low-rank update: W x + B A x."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5 * 0.1)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))      # zero, so training starts at the encoder

    def forward(self, x):
        return self.base(x) + x @ self.a.T @ self.b.T


def spectral_indices(x):
    """The same eight indices as forest.indices, for B x 11 x H x W reflectance. Needs 32-bit input."""
    b2, b3, b4, b6, b8, b11 = (x[:, i] for i in (1, 2, 3, 5, 7, 9))
    fai = b8 - (b4 + (b11 - b4) * (833 - 665) / (1614 - 665))
    fdi = b8 - (b6 + 10 * (b11 - b6) * (833 - 740) / (1614 - 740))
    si = (1 - b2) * (1 - b3) * (1 - b4)
    si = si.sign() * si.abs() ** (1 / 3)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2))
    f = [(b8 - b4) / (b8 + b4), fai, fdi, si, (b3 - b8) / (b3 + b8), b8 - b4, (b8 - b11) / (b8 + b11), bsi]
    return torch.nan_to_num(torch.stack(f, 1)).clamp(-1e3, 1e3)


class SourceAttention(nn.Module):
    """In every pixel, attention over the feature sources; a gate decides how much of the result is passed on."""
    def __init__(self, width, sources=3, heads=4):
        super().__init__()
        self.heads = heads
        self.q = nn.Conv2d(sources * width, width, 1)
        self.k, self.v, self.out = (nn.Conv2d(width, width, 1) for _ in range(3))
        self.source = nn.Parameter(torch.randn(sources, width, 1, 1) * 0.02)
        self.gate = nn.Conv2d((sources + 1) * width, width, 1)

    weigh = staticmethod(lambda a: a.softmax(1))

    def forward(self, feats, details=False):
        b, w, h, c = feats[0].shape
        s = (torch.stack(feats, 1) + self.source).flatten(0, 1)
        split = lambda t, n: t.reshape(b, n, self.heads, w // self.heads, h, c)
        q, k, v = split(self.q(torch.cat(feats, 1)), 1), split(self.k(s), len(feats)), split(self.v(s), len(feats))
        a = ((q * k).sum(3, keepdim=True) / (w // self.heads) ** 0.5)
        a = self.weigh(a.float())                                                       # over sources
        y = self.out((a * v).sum(1).reshape(b, w, h, c))
        g = self.gate(torch.cat([*feats, y], 1)).sigmoid()
        return (g * y, a[:, :, :, 0], g) if details else g * y


class SparseAttention(SourceAttention):
    """The same block with entmax, which can switch a source off completely."""
    weigh = staticmethod(lambda a: entmax15(a, 1))


class Mix(nn.Module):
    """Control for SourceAttention: a plain layer on the same three sources with about as many parameters."""
    def __init__(self, width, sources=3):
        super().__init__()
        target = sum(p.numel() for p in SourceAttention(width, sources).parameters())
        hidden = round((target - width) / (sources * width + 1 + width))
        self.net = nn.Sequential(nn.Conv2d(sources * width, hidden, 1), nn.GELU(), nn.Conv2d(hidden, width, 1))

    def forward(self, feats):
        return self.net(torch.cat(feats, 1))


class Veto(nn.Module):
    """For every image cell, the probability that it holds no debris and should not be looked at."""
    FLOOR = 0.02                                           # a vetoed cell keeps a little weight, so mistakes can be undone

    def __init__(self, dim=384, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -3.)          # training starts close to the model without a veto

    def forward(self, tokens):
        return self.net(tokens).squeeze(-1).float()

    def damp(self, v):
        return torch.log((1 - self.FLOOR) * torch.sigmoid(-v) + self.FLOOR)


def veto_loss(v, y, w, ignore=255):
    """Labelled pixels teach the veto: debris must stay visible, everything else may be vetoed. Both sides count equally."""
    hide, keep = (y != ignore) & (y != 0), y == 0
    loss = F.binary_cross_entropy_with_logits(v, hide.float(), reduction='none') * w
    parts = [loss[m].sum() / w[m].sum() for m in (hide, keep) if m.any()]
    return sum(parts) / len(parts)


class Segmenter(nn.Module):
    size = 224                                             # side of the enlarged window the encoder sees; see resize()
    VETO_AFTER = 8                                         # blocks 1-8 look freely, blocks 9-12 obey the veto

    def __init__(self, method, mean, std, weights=None, classes=11, width=64, index_stats=None):
        super().__init__()
        self.method = method
        self.register_buffer('mean', torch.as_tensor(mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.as_tensor(std).view(1, -1, 1, 1))
        self.encoder = None
        if method != 'pixel_head':
            self.encoder = timm.create_model('vit_small_patch16_224', pretrained=False, in_chans=13, num_classes=0)
            if weights is not None:
                state = {k: v for k, v in weights.items() if not k.startswith('head')}
                self.encoder.load_state_dict(state, strict=True)
            self.encoder.requires_grad_(method.startswith('full'))
            if method in LORA or method in LARGER:
                blocks, rank = {**LORA, **LARGER}[method]
                for i in blocks:
                    attn = self.encoder.blocks[i].attn
                    attn.qkv = LoRA(attn.qkv, rank)
            self.tokens = nn.Conv2d(384, width, 1)
        self.veto, self.veto_map = Veto(width=width) if method in VETO else None, None
        self.veto_answer, self.veto_used = method == 'full_veto_both', method != 'full_veto_unused'
        self.bands = nn.Conv2d(11, width, 1)
        self.fusion = None
        if method in FUSION + SPARSE + BACKGROUND:
            for name, v in zip(('low', 'high', 'index_mean', 'index_std'), index_stats):
                self.register_buffer(name, torch.as_tensor(v).view(1, -1, 1, 1))
            self.subtract = method in BACKGROUND
            self.index = nn.Conv2d(19 if self.subtract else 8, width, 1)
            self.fusion = {'mix': Mix, 'attention': SourceAttention, 'entmax': SparseAttention,
                           'background': SourceAttention}[method.split('_')[-1]](width)
        sources = 1 if self.encoder is None else 2 if self.fusion is None else 3
        self.experts = None                                # corrections per type of water, see watertypes.py
        self.head = nn.Sequential(nn.GELU(), nn.Conv2d(width * sources, width, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(width, classes, 1))

    def forward(self, x):                                  # x: reflectance, B x 11 x 64 x 64
        feats = [self.bands((x - self.mean) / self.std)]
        if self.encoder is not None:
            full = x.new_zeros(len(x), 13, self.size, self.size)
            full[:, BAND_POSITIONS] = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
            t = (self.encode if self.veto is not None else self.encoder.forward_features)(full)[:, self.encoder.num_prefix_tokens:]
            t = self.tokens(t.transpose(1, 2).reshape(len(x), -1, self.size // 16, self.size // 16))
            feats.append(F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False))
        if self.fusion is not None:                        # context, colour and a mix of context, colour and indices
            z = torch.maximum(torch.minimum(spectral_indices(x.float()), self.high), self.low)
            z = (z - self.index_mean) / self.index_std
            if self.subtract:
                water = x.float().flatten(2).median(2).values[:, :, None, None]
                z = torch.cat([z, ((x.float() - water) / self.std).clamp(-10, 10)], 1)
            feats.append(self.fusion([feats[1], feats[0], self.index(z)]))
        feats = torch.cat(feats, 1)
        out = self.head(feats)
        if self.experts is not None:
            out = out + self.experts(x, feats)
        if self.veto_answer:
            out = torch.cat([out[:, :1] + self.veto.damp(self.veto_map)[:, None], out[:, 1:]], 1)
        return out

    def resize(self, size):
        """More, smaller cells per window. The pretrained position marks are interpolated."""
        self.size = size
        self.encoder.set_input_size(img_size=size)
        return self

    def encode(self, full):
        """The encoder with a veto: cells the model has learned to ignore lose weight as attention targets."""
        e = self.encoder
        n = e.num_prefix_tokens
        t = e.norm_pre(e.patch_drop(e._pos_embed(e.patch_embed(full))))
        for i, b in enumerate(e.blocks):
            if i == self.VETO_AFTER:
                v = self.veto(t[:, n:])
                self.veto_map = F.interpolate(v.reshape(-1, 1, 14, 14), size=64, mode='bilinear', align_corners=False)[:, 0]
                mask = F.pad(self.veto.damp(v), (n, 0))[:, None, None]      # the class token is never vetoed
            t = b(t) if i < self.VETO_AFTER or not self.veto_used else b(t, attn_mask=mask.to(t.dtype))
        return e.norm(t)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    """Small U-Net trained from scratch."""
    def __init__(self, mean, std, classes=11, w=32):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.as_tensor(std).view(1, -1, 1, 1))
        self.d1, self.d2, self.d3, self.mid = block(11, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w)
        self.u3, self.u2, self.u1 = block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)
        self.out = nn.Conv2d(w, classes, 1)

    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
        a = self.d1((x - self.mean) / self.std)
        b = self.d2(F.max_pool2d(a, 2))
        c = self.d3(F.max_pool2d(b, 2))
        m = self.mid(F.max_pool2d(c, 2))
        x = self.u3(torch.cat([up(m), c], 1))
        x = self.u2(torch.cat([up(x), b], 1))
        return self.out(self.u1(torch.cat([up(x), a], 1)))


def make_model(method, mean, std, weights=None, index_stats=None):
    return UNet(mean, std) if method == 'unet' else Segmenter(method, mean, std, weights, index_stats=index_stats)
