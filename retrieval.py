"""Do labelled past observations of the same place help in a new region, and does the prediction depend on them?

For each test scene the memory holds labelled pixels of EARLIER scenes of the same Sentinel-2 tile. The class shares
among the k nearest memory pixels are mixed with the model's probabilities. k and the mixing weight come from validation
scenes in the training regions. Only scenes that have an earlier scene of the same tile are scored.

python retrieval.py hispaniola lora_all12        # needs the saved predictions of train.py and forest.py
"""
import argparse, json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from data import ROOT, Marida, region
from forest import features, fit, proba
from metrics import bootstrap, evaluate

CAP = 300                                   # memory pixels per class and scene, so that water does not crowd out the rest
KS, ALPHAS = (5, 20), (0.0, 0.25, 0.5, 0.75)
CONTROLS = ('same_place', 'other_region', 'random_pixels', 'shuffled_labels')
FOREST = 'forest_bands_indices'
date = lambda scene: datetime.strptime(scene.split('_')[0], '%d-%m-%y')
tile = lambda scene: scene.split('_')[1]


def earlier(scene, scenes):
    return [s for s in scenes if tile(s) == tile(scene) and date(s) < date(scene)]


def memory(y, s, keep, rng):
    """Indices of up to CAP pixels per class from each scene in `keep`."""
    out = []
    for scene in keep:
        for c in np.unique(y[s == scene]):
            i = np.flatnonzero((s == scene) & (y == c))
            out.append(rng.choice(i, min(CAP, len(i)), replace=False))
    return np.concatenate(out)


def neighbours(q, m, k):
    m = torch.from_numpy(m).cuda()
    return torch.cat([torch.cdist(part.cuda(), m).topk(k, largest=False).indices for part in
                      torch.from_numpy(q).split(20000)]).cpu().numpy()


def votes(labels, near):
    v = labels[near]
    return np.stack([(v == c).mean(1) for c in range(11)], 1).astype(np.float32)


def retrieve(f, y, s, targets, mf, my, ms, control, seed=0):
    """Votes of the k nearest memory pixels for every pixel of the target scenes, for each k."""
    out = {k: np.zeros((len(y), 11), np.float32) for k in KS}
    rng = np.random.default_rng(seed)
    pool = sorted(set(ms))
    for scene in targets:
        rows = np.flatnonzero(s == scene)
        near_scenes = earlier(scene, pool)
        idx = memory(my, ms, near_scenes, rng)
        if control == 'other_region':       # same memory size, but from other places
            other = memory(my, ms, [p for p in pool if region(tile(p)) != region(tile(scene))], rng)
            idx = rng.choice(other, min(len(idx), len(other)), replace=False)
        labels = rng.permutation(my[idx]) if control == 'shuffled_labels' else my[idx]
        kmax = min(max(KS), len(idx))
        near = (rng.integers(0, len(idx), (len(rows), kmax)) if control == 'random_pixels'
                else neighbours(f[rows], mf[idx], kmax))
        for k in KS:
            out[k][rows] = votes(labels, near[:, :k])
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('split')
    a.add_argument('model', help='neural method to combine with retrieval')
    a.add_argument('--data', default=ROOT / 'data', type=Path)
    a.add_argument('--out', default=ROOT / 'results', type=Path)
    a.add_argument('--seeds', type=int, default=3)
    a = a.parse_args()
    assert a.split != 'official', 'use a held-out region'
    d, out = Marida(a.data), a.out / a.split
    split = d.split(a.split)
    px = {k: d.pixels(v) for k, v in split.items()}
    mean = np.nanmean(px['train'][0], 0)
    raw = {k: features(v[0], mean, 'bands_indices') for k, v in px.items()}
    mu, sd = raw['train'].mean(0), raw['train'].std(0) + 1e-6
    f = {k: (v - mu) / sd for k, v in raw.items()}
    y, s = {k: v[1] for k, v in px.items()}, {k: v[3] for k, v in px.items()}
    known = {'f': np.concatenate([f['train'], f['val']]), 'y': np.concatenate([y['train'], y['val']]),
             's': np.concatenate([s['train'], s['val']])}
    targets = {'val': [t for t in sorted(set(s['val'])) if earlier(t, set(known['s']))],
               'test': [t for t in sorted(set(s['test'])) if earlier(t, set(s['test']))]}
    rows = {k: np.isin(s[k], targets[k]) for k in targets}
    report = {'split': a.split, 'test_scenes': targets['test'], 'val_scenes': targets['val'],
              'test_debris_pixels': int((y['test'][rows['test']] == 0).sum()), 'results': {}}
    val_votes = retrieve(f['val'], y['val'], s['val'], targets['val'], known['f'], known['y'], known['s'], 'same_place')
    test_votes = {}
    for c in CONTROLS:
        mem = (f['test'], y['test'], s['test'])
        if c == 'other_region':             # the held-out region's own earlier scenes set the size only
            mem = tuple(np.concatenate([known[k], t]) for k, t in zip('fys', mem))
        test_votes[c] = retrieve(f['test'], y['test'], s['test'], targets['test'], *mem, c)
    yt, st = y['test'][rows['test']], s['test'][rows['test']]
    cms = {}
    for method in (FOREST, a.model):
        for seed in range(a.seeds):
            z = np.load(out / f'{method}_s{seed}.npz')
            pv, pt = z['val_prob'].astype(np.float32)[rows['val']], z['prob'].astype(np.float32)[rows['test']]
            grid = {(k, w): evaluate(y['val'][rows['val']], (1 - w) * pv + w * val_votes[k][rows['val']],
                                     s['val'][rows['val']])[0]['macro_f1'] for k in KS for w in ALPHAS}
            k, w = max(grid, key=grid.get)
            entries = {'no_retrieval': pt, **{c: (1 - w) * pt + w * v[k][rows['test']] for c, v in test_votes.items()}}
            for name, p in entries.items():
                res, cm = evaluate(yt, p, st)
                res.update(k=k, weight=w, changed=float((p.argmax(1) != pt.argmax(1)).mean()))
                report['results'].setdefault(f'{method}+{name}', []).append(res)
                cms.setdefault(f'{method}+{name}', []).append(cm)
    # strong baseline: give the same earlier scenes to the forest as extra training data (slow, so kept if present)
    path, extra = out / f'retrieval_{a.model}.json', f'{FOREST}+retrained'
    old = json.loads(path.read_text()) if path.exists() else {'results': {}}
    leaf = json.loads((out / f'{FOREST}_s0.json').read_text())['leaf']
    for seed in range(0 if extra in old['results'] else a.seeds):
        p = np.zeros((len(y['test']), 11), np.float32)
        for t in targets['test']:
            e = np.isin(s['test'], earlier(t, set(s['test'])))
            rf = fit(np.concatenate([raw['train'], raw['test'][e]]), np.concatenate([y['train'], y['test'][e]]),
                     np.concatenate([px['train'][2], px['test'][2][e]]), leaf, seed)
            p[s['test'] == t] = proba(rf, raw['test'][s['test'] == t])
        res, cm = evaluate(yt, p[rows['test']], st)
        report['results'].setdefault(extra, []).append(res)
        cms.setdefault(extra, []).append(cm)
    report['intervals'] = {n: {m: bootstrap(np.stack(c), metric=m) for m in ('iou', 'macro_f1')} for n, c in cms.items()}
    if extra in old['results']:
        report['results'][extra], report['intervals'][extra] = old['results'][extra], old['intervals'][extra]
    # does same-place retrieval beat no retrieval and each control on the same scenes?
    report['same_place_minus'] = {
        f'{m}+{c}': {k: bootstrap(np.stack(cms[f'{m}+same_place']), np.stack(cms[f'{m}+{c}']), k) for k in ('iou', 'macro_f1')}
        for m in (FOREST, a.model) for c in ('no_retrieval', *CONTROLS[1:])}
    path.write_text(json.dumps(report, indent=1))
    for n, r in report['results'].items():
        print(f'{n:42}', {m: round(float(np.mean([q[m] for q in r])), 3) for m in r[0]})
    for n, r in report['same_place_minus'].items():
        print(f'same_place minus {n:42}', {k: [round(x, 3) for x in v] for k, v in r.items()})


if __name__ == '__main__':
    main()
