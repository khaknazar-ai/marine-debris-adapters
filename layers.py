"""Look inside a trained model: what does each of the 12 blocks see?

python layers.py central_america      # needs results/<split>/full_s0.pth, see train.py --save-weights

Writes results/<split>/layers.npz (features and attention of example crops) and layers.json (probes and ablation).
"""
import argparse, json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from data import CLASSES, IGNORE, ROOT, Marida
from metrics import evaluate
from models import make_model
from train import CROP, GpuData, predict

GRID = 14                                     # tokens per side


@torch.no_grad()
def inside(model, x):
    """Tokens after the patch embedding and after every block (13 x B x 196 x 384) and attention (12 x B x 6 x 197 x 197)."""
    enc, inputs, outs, hooks = model.encoder, [], [], []
    hooks.append(enc.blocks[0].register_forward_pre_hook(lambda m, i: outs.append(i[0])))
    for b in enc.blocks:
        hooks.append(b.register_forward_hook(lambda m, i, o: outs.append(o)))
        hooks.append(b.attn.register_forward_pre_hook(lambda m, i: inputs.append(i[0])))
    model.eval()
    logits = model(x)
    for h in hooks:
        h.remove()
    att = []
    for b, z in zip(enc.blocks, inputs):
        n, t, c = z.shape
        q, k, _ = b.attn.qkv(z).reshape(n, t, 3, b.attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        att.append((q @ k.transpose(-2, -1) * b.attn.scale).softmax(-1))
    return logits, torch.stack(outs)[:, :, enc.num_prefix_tokens:], torch.stack(att)


def crop_grid(d, idx):
    """Every labelled 64 x 64 crop of the given patches."""
    return np.array([(i, a, b) for i in idx for a in range(0, 256, CROP) for b in range(0, 256, CROP)
                     if (d.labels[i, a:a + CROP, b:b + CROP] != IGNORE).any()])


def token_pixels(d, grid, rng, per_class=1500):
    """At most `per_class` labelled pixels per class: crop number, token number, class, scene."""
    rows = []
    for n, (i, a, b) in enumerate(grid):
        y = d.labels[i, a:a + CROP, b:b + CROP]
        r, c = np.nonzero(y != IGNORE)
        rows.append(np.stack([np.full(len(r), n), (r * GRID // CROP) * GRID + c * GRID // CROP, y[r, c]], 1))
    rows = np.concatenate(rows)
    if per_class:
        rows = np.concatenate([rng.permutation(rows[rows[:, 2] == k])[:per_class] for k in range(11)])
    return rows


def token_features(model, data, grid, rows, bs=64):
    """Features of the tokens that hold the chosen pixels, in every layer (13 x tokens x 384), and the token of each pixel."""
    rows, where = np.unique(rows[:, :2], axis=0, return_inverse=True)
    out = np.zeros((13, len(rows), 384), np.float16)
    for s in range(0, len(grid), bs):
        g = torch.tensor(grid[s:s + bs], device=data.device)
        with torch.autocast(data.device, torch.bfloat16):
            _, t, _ = inside(model, data.crops(g[:, 0], g[:, 1:])[0])
        m = (rows[:, 0] >= s) & (rows[:, 0] < s + bs)
        out[:, m] = t[:, rows[m, 0] - s, rows[m, 1]].float().cpu().numpy()
    return out, where.ravel()


def probe(model, data, parts):
    """A linear classifier on each layer, fitted on training regions and scored on the held-out region."""
    f = {k: token_features(model, data, *v) for k, v in parts.items()}
    y = {k: v[1][:, 2] for k, v in parts.items()}
    scenes = data.d.scenes[parts['test'][0][parts['test'][1][:, 0], 0]]
    res = []
    for l in range(13):
        a, b = (f[k][0][l].astype(np.float32) for k in ('train', 'test'))
        a = a[f['train'][1]]
        mean, std = a.mean(0), a.std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=300, class_weight='balanced').fit((a - mean) / std, y['train'])
        p = np.zeros((len(y['test']), 11), np.float32); p[:, clf.classes_] = clf.predict_proba((b - mean) / std)[f['test'][1]]
        r = evaluate(y['test'], p, scenes)[0]
        res.append({k: round(r[k], 4) for k in ('iou', 'macro_f1', 'ap')})
    return res


class Without(torch.nn.Module):
    """The model with one source replaced by its mean over the training pixels' crops."""
    def __init__(self, model, part, mean):
        super().__init__()
        self.model, self.part, self.mean = model, part, mean

    def forward(self, x):
        h = getattr(self.model, self.part).register_forward_hook(lambda m, i, o: self.mean.to(o.dtype).expand_as(o))
        out = self.model(x)
        h.remove()
        return out


@torch.no_grad()
def source_mean(model, part, x):
    kept = []
    h = getattr(model, part).register_forward_hook(lambda m, i, o: kept.append(o.float().mean((0, 2, 3), keepdim=True)))
    for s in x.split(64):
        model(s)
    h.remove()
    return torch.stack(kept).mean(0)


def examples(d, grid, prob, idx):
    """One crop per question, chosen by a fixed rule: the most labelled (or most missed) pixels of a class."""
    pred = np.full((len(d.patches), 256, 256), IGNORE, np.uint8)
    n = 0
    for i in idx:
        m = d.labels[i] != IGNORE
        pred[i][m] = prob[n:n + m.sum()].argmax(1); n += m.sum()
    cut = lambda a, g: a[g[0], g[1]:g[1] + CROP, g[2]:g[2] + CROP]
    y, p = np.stack([cut(d.labels, g) for g in grid]), np.stack([cut(pred, g) for g in grid])
    count = lambda m: m.sum((1, 2))
    rules = [('debris_found', 0, count((y == 0) & (p == 0))), ('debris_missed', 0, count((y == 0) & (p != 0))),
             ('sediment', 7, count(y == 7)), ('ship', 4, count(y == 4)), ('clouds', 5, count(y == 5)),
             ('sargassum', 1, count(y == 1))]
    chosen, used = [], set()
    for name, k, score in rules:
        for j in np.argsort(-score):
            if score[j] and d.scenes[grid[j][0]] + str(k) not in used:        # another scene for the second debris crop
                used.add(d.scenes[grid[j][0]] + str(k)); chosen.append((name, k, int(j))); break
    return chosen, y, p


def main():
    a = argparse.ArgumentParser()
    a.add_argument('split')
    a = a.parse_args()
    out, d, rng = ROOT / 'results' / a.split, Marida(), np.random.default_rng(0)
    split = d.split(a.split)
    data = GpuData(d, split, 'cuda')
    weights = torch.load(ROOT / 'data/vit_small_patch16_224_sentinel2_all_dino-36bcc127.pth', map_location='cpu', weights_only=True)
    model = make_model('full', data.mean, data.std).cuda()
    model.load_state_dict(torch.load(out / 'full_s0.pth', weights_only=True))
    before = make_model('full', data.mean, data.std, weights).cuda()             # the encoder before fine-tuning
    grid = {k: crop_grid(d, split[k]) for k in ('train', 'test')}
    parts = {'train': (grid['train'], token_pixels(d, grid['train'], rng)), 'test': (grid['test'], token_pixels(d, grid['test'], rng, None))}
    info = {'probe': {'fine_tuned': probe(model, data, parts), 'pretrained': probe(before, data, parts)},
            'probe_pixels': {k: len(v[1]) for k, v in parts.items()}}

    truth = (lambda p: (p[1], p[3]))(d.pixels(split['test']))
    g = torch.tensor(rng.permutation(grid['train'])[:512], device='cuda')
    x = data.crops(g[:, 0], g[:, 1:])[0]
    prob = predict(model, data, split['test'])
    info['sources'] = {'both': evaluate(truth[0], prob, truth[1])[0]}
    for name, part in (('without_context', 'tokens'), ('without_colour', 'bands')):
        info['sources'][name] = evaluate(truth[0], predict(Without(model, part, source_mean(model, part, x)), data, split['test']), truth[1])[0]

    chosen, y, p = examples(d, grid['test'], prob, split['test'])
    g = torch.tensor(grid['test'][[j for *_, j in chosen]], device='cuda')
    x = data.crops(g[:, 0], g[:, 1:])[0]
    logits, tok, att = inside(model, x)
    # three main directions of the features in each layer, from crops of the whole held-out region: colours are comparable between crops
    many = torch.tensor(rng.permutation(grid['test'])[:256], device='cuda')
    ref = torch.cat([inside(model, data.crops(m[:, 0], m[:, 1:])[0])[1] for m in many.split(64)], 1).flatten(1, 2)
    pca = []
    for l in range(13):
        mean = ref[l].mean(0); v = torch.linalg.svd(ref[l] - mean, full_matrices=False)[2][:3]
        r = (ref[l] - mean) @ v.T; lo, hi = r.quantile(.02, 0), r.quantile(.98, 0)
        pca.append((((tok[l] - mean) @ v.T - lo) / (hi - lo)).clamp(0, 1))
    np.savez_compressed(out / 'layers.npz', image=x.cpu().numpy(), truth=y[[j for *_, j in chosen]], prediction=logits.argmax(1).cpu().numpy().astype(np.uint8),
                        debris=logits.softmax(1)[:, 0].cpu().numpy(), pca=torch.stack(pca).cpu().numpy(), attention=att.cpu().numpy().astype(np.float32))
    info['examples'] = [{'name': n, 'class': CLASSES[k], 'class_id': k, 'patch': str(d.patches[grid['test'][j][0]]), 'row_col': grid['test'][j][1:].tolist()} for n, k, j in chosen]
    (out / 'layers.json').write_text(json.dumps(info, indent=1, default=float))
    for k, v in info['probe'].items():
        print(k, *[f"{l}: debris {r['iou']:.2f} f1 {r['macro_f1']:.2f}" for l, r in enumerate(v)], sep='\n  ')
    print(json.dumps(info['sources'], indent=1), json.dumps(info['examples'], indent=1))


if __name__ == '__main__':
    main()
