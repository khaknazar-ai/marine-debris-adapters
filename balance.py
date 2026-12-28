"""How to handle rare classes: crop sampling and loss weights, compared on the official validation scenes only.

python balance.py frozen
"""
import sys
import torch
import train
from data import ROOT, Marida
from metrics import evaluate

d = Marida()
split = d.split('official')
_, y, _, s = d.pixels(split['val'])
weights = torch.load(ROOT / 'data/vit_small_patch16_224_sentinel2_all_dino-36bcc127.pth', weights_only=True)
data = train.GpuData(d, split, 'cuda')
for method in sys.argv[1:]:
    for train.SAMPLING, train.WEIGHTING in ((0.5, 0), (0, 0), (0.5, 0.5), (0, 0.5), (0.5, 1), (0, 1)):
        count = torch.tensor([float(len(l)) for l in data.loc], device='cuda')
        data.class_p, data.class_w = count ** train.SAMPLING, (count.sum() / count) ** train.WEIGHTING
        model, info = train.run(method, 1e-3, 0, data, {'val': (y, s)}, 500, weights)
        r = evaluate(y, train.predict(model, data, split['val']), s)[0]
        print(f'{method:12} sampling={train.SAMPLING} weighting={train.WEIGHTING}', {k: round(v, 3) for k, v in r.items()}, info['seconds'], flush=True)
