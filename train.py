"""Train every neural model on one split. Learning rate and checkpoint are chosen on validation scenes only.

python train.py official            # or: central_america, hispaniola, other
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from data import IGNORE, ROOT, Marida
from forest import features
from losses import lovasz
from metrics import evaluate
from models import METHODS, make_model, veto_loss
from watertypes import SUFFIXES, WaterExperts, find_types

CROP = 64                           # methods with _near look at 32 x 32 pixels, so one cell covers 2.3 pixels instead of 4.6; see run()
VETO_WEIGHT = 0.5
LOVASZ_WEIGHT = 0.5      # methods ending in _lovasz add a loss that follows debris IoU; chosen in the short screening, see screen.py
HEAD_LR = 1e-3
REST = float(os.environ.get('GPU_REST', 0))     # seconds of rest per second of GPU work, to keep a laptop cool
SAMPLING, WEIGHTING = 0.0, 0.5      # powers of the class frequency; chosen on validation, see balance.py
# Three learning rates per method. For adapters and full fine-tuning the rate applies to the encoder part.
RATES = {'full': (1e-5, 3e-5, 1e-4), 'lora': (3e-4, 1e-3, 3e-3), 'frozen': (3e-4, 1e-3, 3e-3),
         'scratch': (1e-3, 3e-3, 1e-2)}
rates = lambda m: RATES[m if m in RATES else 'lora' if m.startswith('lora') else 'full' if m.startswith('full') else 'scratch']


class GpuData:
    """All patches in GPU memory. Missing values are replaced by the training mean of the band."""
    def __init__(self, d, split, device):
        self.d, self.split, self.device = d, split, device
        self.mean, self.std = d.band_stats(split['train'])
        z = features(d.pixels(split['train'])[0], self.mean, 'bands_indices')[:, 11:]
        low, high = np.percentile(z, [1, 99], axis=0).astype(np.float32)       # ratios of small numbers have wild outliers
        z = z.clip(low, high)
        self.index_stats = low, high, z.mean(0), z.std(0)
        self.x = torch.from_numpy(np.array(d.images)).to(device)
        for b in range(11):
            band = self.x[:, b]
            band[~torch.isfinite(band)] = float(self.mean[b])
        self.y = torch.from_numpy(d.labels).long().to(device)
        self.w = 1 / torch.from_numpy(d.conf).float().clamp(min=1).to(device)
        p, r, c = np.nonzero(d.labels[split['train']] != IGNORE)
        p = split['train'][p]
        cls = d.labels[p, r, c]
        self.loc = [torch.tensor(np.stack([p[cls == k], r[cls == k], c[cls == k]], 1), device=device) for k in range(11)]
        self.class_p = torch.tensor([len(l) ** SAMPLING if len(l) else 0. for l in self.loc], device=device)
        count = torch.tensor([float(len(l)) for l in self.loc], device=device)
        self.class_w = torch.where(count > 0, (count.sum() / count.clamp(min=1)) ** WEIGHTING, 0.)

    def batch(self, n, g):
        """Random crops around labelled pixels, starting from a class drawn with probability class_p."""
        ks = torch.multinomial(self.class_p, n, replacement=True, generator=g).tolist()
        pos = torch.stack([self.loc[k][torch.randint(len(self.loc[k]), (1,), generator=g, device=self.device)[0]] for k in ks])
        top = (pos[:, 1:] - torch.randint(CROP, (n, 2), generator=g, device=self.device)).clamp(0, 256 - CROP)
        x, y, w = self.crops(pos[:, 0], top)
        for i, k in enumerate(torch.randint(8, (n,), generator=g, device=self.device).tolist()):   # flips, rotations
            t = lambda a: torch.rot90(a.flip(-1) if k > 3 else a, k % 4, (-2, -1))
            x[i], y[i], w[i] = t(x[i]), t(y[i]), t(w[i])
        return x, y, w

    def crops(self, p, top):
        r = top[:, 0, None, None] + torch.arange(CROP, device=self.device)[None, :, None]
        c = top[:, 1, None, None] + torch.arange(CROP, device=self.device)[None, None, :]
        p = p[:, None, None]
        return self.x[p, :, r, c].permute(0, 3, 1, 2).float(), self.y[p, r, c], self.w[p, r, c]


@torch.no_grad()
def predict(model, data, idx, bs=128):
    """Class probabilities for the labelled pixels, in the same order as Marida.pixels()."""
    model.eval()
    grid = [(i, a, b) for i in idx for a in range(0, 256, CROP) for b in range(0, 256, CROP)
            if (data.d.labels[i, a:a + CROP, b:b + CROP] != IGNORE).any()]
    prob = np.zeros((len(idx), 256, 256, 11), np.float16)
    row = {i: k for k, i in enumerate(idx)}
    for s in range(0, len(grid), bs):
        g = torch.tensor(grid[s:s + bs], device=data.device)
        x, _, _ = data.crops(g[:, 0], g[:, 1:])
        with torch.autocast(data.device, torch.bfloat16):
            out = model(x)
        out = out.float().softmax(1).permute(0, 2, 3, 1).cpu().numpy()
        for (i, a, b), o in zip(grid[s:s + bs], out):
            prob[row[i], a:a + CROP, b:b + CROP] = o
    return prob[data.d.labels[idx] != IGNORE].astype(np.float32)


def run(method, lr, seed, data, truth, steps, weights, every=250, bs=32):
    torch.manual_seed(seed)
    g = torch.Generator(data.device).manual_seed(seed)
    global CROP
    CROP = 32 if '_near' in method else 64
    kind = next((s for s in SUFFIXES if method.endswith(s)), '')
    model = make_model(method.removesuffix(kind).removesuffix('_lovasz').removesuffix('_near'), data.mean, data.std, weights, data.index_stats)
    if kind:
        data.types = getattr(data, 'types', None) or find_types(data.x, data.split['train'])
        model.experts = WaterExperts(data.types, SUFFIXES[kind])
    model.to(data.device)
    enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('encoder')]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('encoder')]
    groups = [{'params': rest, 'lr': HEAD_LR if enc else lr}] + ([{'params': enc, 'lr': lr}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    peak = [q['lr'] for q in groups]
    best, start = (-1, None, 0), time.time()
    for step in range(1, steps + 1):
        for q, top in zip(opt.param_groups, peak):                # short warm-up, then cosine decay
            q['lr'] = top * min(step / 100, 0.5 * (1 + np.cos(np.pi * step / steps)))
        tick = time.time()
        model.train()
        x, y, w = data.batch(bs, g)
        with torch.autocast(data.device, torch.bfloat16):
            out = model(x)
        loss = F.cross_entropy(out.float(), y, ignore_index=IGNORE, reduction='none')
        conf = w
        w = w * (y != IGNORE) * data.class_w[y.clamp(max=10)]
        loss = (loss * w).sum() / w.sum()
        if getattr(model, 'veto', None) is not None:
            loss = loss + VETO_WEIGHT * veto_loss(model.veto_map, y, conf)
        if '_lovasz' in method and (y == 0).any():
            loss = loss + LOVASZ_WEIGHT * lovasz(out.float().softmax(1)[:, 0], y == 0, conf * (y != IGNORE))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for q in groups for p in q['params']], 1.0)
        opt.step()
        if REST:
            torch.cuda.synchronize()
            time.sleep(REST * (time.time() - tick))
        if step % every == 0 or step == steps:
            v = evaluate(truth['val'][0], predict(model, data, data.split['val']), truth['val'][1])[0]['macro_f1']
            if v > best[0]:
                best = (v, {n: t.detach().clone() for n, t in model.state_dict().items()}, step)
    model.load_state_dict(best[1])
    info = {'method': method, 'lr': lr, 'seed': seed, 'val_macro_f1': best[0], 'best_step': best[2],
            'seconds': round(time.time() - start, 1), 'encoder_params': sum(p.numel() for p in enc),
            'trainable_params': sum(p.numel() for p in enc + rest)}
    return model, info


def main():
    a = argparse.ArgumentParser()
    a.add_argument('split')
    a.add_argument('--data', default=ROOT / 'data', type=Path)
    a.add_argument('--out', default=ROOT / 'results', type=Path)
    a.add_argument('--weights', default=ROOT / 'data/vit_small_patch16_224_sentinel2_all_dino-36bcc127.pth')
    a.add_argument('--methods', nargs='+', default=METHODS)
    a.add_argument('--steps', type=int, default=1500)
    a.add_argument('--seeds', type=int, default=3)
    a.add_argument('--save-weights', action='store_true', help='keep the model of seed 0')
    a.add_argument('--extra', type=Path, help='folder with extra training patches made by mados.py')
    a = a.parse_args()
    device = 'cuda'
    d = Marida(a.data)
    if a.extra:
        d.add_training(a.extra)
    split = d.split(a.split)
    data = GpuData(d, split, device)
    truth = {s: (lambda p: (p[1], p[3]))(d.pixels(split[s])) for s in ('val', 'test')}
    weights = None if a.weights == 'none' else torch.load(a.weights, map_location='cpu', weights_only=True)
    out = a.out / a.split
    out.mkdir(parents=True, exist_ok=True)
    for method in a.methods:
        name = method + ('_' + a.extra.name if a.extra else '')
        if (out / f'{name}_s{a.seeds - 1}.npz').exists():         # finished earlier on this computer
            continue
        trials = [(lr, *run(method, lr, 0, data, truth, a.steps, weights)) for lr in rates(method)]
        lr = max(trials, key=lambda t: t[2]['val_macro_f1'])[0]
        log = [t[2] for t in trials]
        kept = [next(t[1:] for t in trials if t[0] == lr)]
        del trials
        for seed in range(a.seeds):
            model, info = kept[0] if seed == 0 else run(method, lr, seed, data, truth, a.steps, weights)
            prob = predict(model, data, split['test'])            # the test set is read here and nowhere else
            res, cms = evaluate(*truth['test'][:1], prob, truth['test'][1])
            if a.save_weights and seed == 0:
                torch.save(model.state_dict(), out / f'{name}_s0.pth')
            np.savez_compressed(out / f'{name}_s{seed}.npz', prob=prob.astype(np.float16), cms=cms,
                                val_prob=predict(model, data, split['val']).astype(np.float16))
            (out / f'{name}_s{seed}.json').write_text(json.dumps({**info, 'test': res, 'trials': log}, indent=1))
            print(a.split, name, f'lr={lr:g} seed={seed} val={info["val_macro_f1"]:.3f}',
                  {k: round(v, 3) for k, v in res.items()}, f'{info["seconds"]}s', flush=True)
        del kept
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
