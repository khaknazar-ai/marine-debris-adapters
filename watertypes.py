"""One expert per type of water. The type comes from the image itself, so it also works in a region never seen in training.

Every 64 x 64 crop is described by its median colour (11 bands, no labels). K-means on the training patches finds the
types. The shared head answers for every crop; each expert adds a correction, weighted by how close the crop is to its type.
Corrections start at zero, so an expert with little debris to learn from leaves the shared answer as it is.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn

TYPES = 4
# method suffix -> does the type decide who speaks? The control has the same experts, but all of them always speak equally.
SUFFIXES = {'_watertypes': True, '_equalexperts': False}


def colour(x):
    """Median colour of each crop, B x 11 x H x W reflectance -> B x 11, on a log scale because clouds are 20 times brighter."""
    return torch.log(x.float().flatten(2).median(2).values.clamp(min=1e-3) + 0.005)


def find_types(x, patches, size=64):
    """Centres of the water types, darkest first, from every crop of the given (training) patches."""
    c = torch.cat([colour(x[int(i)].float().unfold(1, size, size).unfold(2, size, size).flatten(1, 2).transpose(0, 1))
                   for i in patches]).cpu().numpy()
    mean, std = c.mean(0), c.std(0)
    z = (c - mean) / std
    km = KMeans(TYPES, n_init=10, random_state=0).fit(z)
    centres = km.cluster_centers_[np.argsort(km.cluster_centers_.mean(1))]
    spread = ((z[:, None] - centres[None]) ** 2).sum(-1).min(1).mean()       # how far a crop usually is from its type
    return tuple(np.asarray(a, np.float32) for a in (mean, std, centres, spread))


class WaterExperts(nn.Module):
    def __init__(self, stats, by_type, inputs=192, width=32, classes=11):
        super().__init__()
        for name, v in zip(('mean', 'std', 'centres', 'spread'), stats):
            self.register_buffer(name, torch.as_tensor(v))
        self.by_type = by_type
        self.experts = nn.ModuleList(nn.Sequential(nn.GELU(), nn.Conv2d(inputs, width, 3, padding=1), nn.GELU(),
                                                   nn.Conv2d(width, classes, 1)) for _ in range(len(self.centres)))
        for e in self.experts:
            nn.init.zeros_(e[-1].weight)
            nn.init.zeros_(e[-1].bias)

    def weights(self, x):
        if not self.by_type:
            return x.new_full((len(x), len(self.centres)), 1 / len(self.centres), dtype=torch.float32)
        z = (colour(x) - self.mean) / self.std
        return (-((z[:, None] - self.centres) ** 2).sum(-1) / self.spread).softmax(1)

    def forward(self, x, feats):
        w = self.weights(x)
        return sum(w[:, k, None, None, None] * e(feats) for k, e in enumerate(self.experts))
