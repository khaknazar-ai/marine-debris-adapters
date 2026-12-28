"""Sentinel-2 ViT-S with LoRA adapters in chosen blocks, a small shared head, and two models without the encoder."""
import timm
import torch
import torch.nn.functional as F
from torch import nn

# MARIDA has 11 of the 13 Sentinel-2 bands. Bands 9 and 10 are missing and stay zero.
BAND_POSITIONS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
# name -> (blocks with adapters, rank). Every variant has the same number of adapter parameters.
LORA = {'lora_first4': (range(0, 4), 12), 'lora_middle4': (range(4, 8), 12), 'lora_last4': (range(8, 12), 12),
        'lora_all12': (range(12), 4)}
METHODS = ['pixel_head', 'unet', 'frozen', *LORA, 'full']


class LoRA(nn.Module):
    """Frozen linear layer plus a trainable low-rank update: W x + B A x."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5 * 0.1)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))      # zero, so training starts at the encoder

    def forward(self, x):
        return self.base(x) + x @ self.a.T @ self.b.T


class Segmenter(nn.Module):
    def __init__(self, method, mean, std, weights=None, classes=11, width=64):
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
            self.encoder.requires_grad_(method == 'full')
            if method in LORA:
                blocks, rank = LORA[method]
                for i in blocks:
                    attn = self.encoder.blocks[i].attn
                    attn.qkv = LoRA(attn.qkv, rank)
            self.tokens = nn.Conv2d(384, width, 1)
        self.bands = nn.Conv2d(11, width, 1)
        self.head = nn.Sequential(nn.GELU(), nn.Conv2d(width * (1 if self.encoder is None else 2), width, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(width, classes, 1))

    def forward(self, x):                                  # x: reflectance, B x 11 x 64 x 64
        feats = [self.bands((x - self.mean) / self.std)]
        if self.encoder is not None:
            full = x.new_zeros(len(x), 13, 224, 224)
            full[:, BAND_POSITIONS] = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
            t = self.encoder.forward_features(full)[:, self.encoder.num_prefix_tokens:]
            t = self.tokens(t.transpose(1, 2).reshape(len(x), 384, 14, 14))
            feats.append(F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False))
        return self.head(torch.cat(feats, 1))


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


def make_model(method, mean, std, weights=None):
    return UNet(mean, std) if method == 'unet' else Segmenter(method, mean, std, weights)
