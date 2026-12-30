"""Quick screening of formulas: short runs, one learning rate, validation scenes only. The test set is never read.

python screen.py official            # writes results/screen/<split>.jsonl; every line is one run
"""
import contextlib, copy, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import attention
import losses
from data import IGNORE, ROOT, Marida
from metrics import evaluate
from models import make_model
import train
from train import HEAD_LR, REST, GpuData, predict

STEPS, LR, EXTRA, EMA = 500, 3e-5, 0.5, 0.99
VARIANTS = {'full': ('full', None),                                  # known to be worse than base: checks the screening itself
            'base': ('full_indices_attention', None), 'dice': ('full_indices_attention', losses.dice),
            'lovasz': ('full_indices_attention', losses.lovasz), 'entmax': ('full_indices_entmax', None), 'background': ('full_indices_background', None),
            **{k: ('full_indices_attention', None) for k in attention.FORMULAS + attention.SATELLITE + list(attention.LOOPS)}}

# (window in 10 m pixels, side after enlargement): the default is 64 and 224, one cell covers 4.6 pixels
SIZES = {'small_cells': (64, 320), 'near': (32, 224), 'wide': (128, 224),
         'nearer': (16, 224), 'near_lovasz': (32, 224),
         'near_same_cells': (32, 112)}                      # control: a small window with cells as large as in the base
VARIANTS.update({k: ('full_indices_attention', losses.lovasz if k.endswith('lovasz') else None) for k in SIZES})

VARIANTS.update({f'near+{k}': ('full_indices_attention', None) for k in [*attention.LOOPS, *attention.EXPERTS]})


def run(name, seed, data, weights, steps=STEPS, average=True):
    method, extra = VARIANTS[name]
    torch.manual_seed(seed)
    g = torch.Generator(data.device).manual_seed(seed)               # every variant sees the same batches
    model = make_model(method, data.mean, data.std, weights, data.index_stats)
    base, _, change = name.rpartition('+')                             # near+loop2: the loop inside the closer window
    if change in attention.FORMULAS + attention.SATELLITE + [*attention.LOOPS, *attention.EXPERTS]:
        attention.adapt(model, change)
    train.CROP, size = SIZES.get(base or name, (64, 224))
    if size != 224:
        model.resize(size)
    model.to(data.device)
    pretrained = lambda n: n.startswith('encoder') and 'extra' not in n
    enc = [p for n, p in model.named_parameters() if pretrained(n)]
    rest = [p for n, p in model.named_parameters() if not pretrained(n)]
    opt = torch.optim.AdamW([{'params': rest, 'lr': HEAD_LR}, {'params': enc, 'lr': LR}], weight_decay=0.01, fused=True)
    mean_model = copy.deepcopy(model) if average else None                                # running average of the weights
    for step in range(1, steps + 1):
        for q, top in zip(opt.param_groups, (HEAD_LR, LR)):
            q['lr'] = top * min(step / 50, 0.5 * (1 + np.cos(np.pi * step / steps)))
        attention.set_progress(model, 4 * step / steps)              # the dex term takes over in the first quarter
        tick = time.time()
        model.train()
        x, y, conf = data.batch(32, g)
        with torch.autocast(data.device, torch.bfloat16):
            out = model(x)
        out, seen = out.float(), (y != IGNORE)
        w = conf * seen * data.class_w[y.clamp(max=10)]
        loss = (F.cross_entropy(out, y, ignore_index=IGNORE, reduction='none') * w).sum() / w.sum()
        if extra and (y == 0).any():
            loss = loss + EXTRA * extra(out.softmax(1)[:, 0], y == 0, conf * seen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*rest, *enc], 1.0)
        opt.step()
        with torch.no_grad() if average else contextlib.nullcontext():
            if average: torch._foreach_lerp_(list(mean_model.parameters()), list(model.parameters()), 1 - min(EMA, step / (step + 9)))
        if REST:
            torch.cuda.synchronize()
            time.sleep(REST * (time.time() - tick))
    return model, mean_model


if __name__ == '__main__':
    split, names, seeds = sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else list(VARIANTS), int(os.environ.get('SEEDS', 2))
    d = Marida(ROOT / 'data')
    parts = {k: v for k, v in d.split(split).items() if k != 'test'}
    data = GpuData(d, parts, 'cuda')
    y, scenes = (lambda p: (p[1], p[3]))(d.pixels(parts['val']))
    weights = torch.load(ROOT / 'data/vit_small_patch16_224_sentinel2_all_dino-36bcc127.pth', map_location='cpu', weights_only=True)
    out = ROOT / 'results/screen'
    out.mkdir(parents=True, exist_ok=True)
    average = os.environ.get('AVERAGE', '1') == '1'
    for seed in range(int(os.environ.get('FIRST', 0)), seeds):
        for name in names:
            start = time.time()
            for tag, model in zip(('', '+average'), run(name, seed, data, weights, average=average)):
                if model is None:
                    continue
                r = {k: round(v, 4) for k, v in evaluate(y, predict(model, data, parts['val']), scenes)[0].items()}
                line = json.dumps({'split': split, 'variant': name + tag, 'seed': seed, **r, 'seconds': round(time.time() - start, 1)})
                print(line, flush=True)
                with open(out / f'{split}.jsonl', 'a') as f:
                    f.write(line + '\n')
