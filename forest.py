"""Random forest on single pixels: the strong simple baseline.

python forest.py official            # or: central_america, hispaniola, other
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from data import ROOT, Marida
from metrics import evaluate

LEAF = (1, 5, 20)               # three trials, as for the neural models; 1 is the setting of the MARIDA authors
FEATURES = ('bands', 'bands_indices')


def indices(x):
    """The eight spectral indices of the MARIDA baseline (formulas from the authors' MIT-licensed code)."""
    b2, b3, b4, b6, b8, b11 = (x[:, i] for i in (1, 2, 3, 5, 7, 9))
    with np.errstate(all='ignore'):
        fai = b8 - (b4 + (b11 - b4) * (833 - 665) / (1614 - 665))
        fdi = b8 - (b6 + 10 * (b11 - b6) * (833 - 740) / (1614 - 740))
        si = np.cbrt((1 - b2) * (1 - b3) * (1 - b4))
        bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2))
        f = [(b8 - b4) / (b8 + b4), fai, fdi, si, (b3 - b8) / (b3 + b8), b8 - b4, (b8 - b11) / (b8 + b11), bsi]
    return np.clip(np.nan_to_num(np.stack(f, 1)), -1e3, 1e3).astype(np.float32)


def features(x, mean, kind):
    x = np.where(np.isfinite(x), x, mean)
    return x if kind == 'bands' else np.concatenate([x, indices(x)], 1)


def fit(x, y, w, leaf, seed, jobs=3):
    return RandomForestClassifier(125, max_depth=20, min_samples_leaf=leaf, class_weight='balanced_subsample',
                                  random_state=seed, n_jobs=jobs).fit(x, y, sample_weight=w)


def proba(rf, x):
    p = np.zeros((len(x), 11), np.float32)
    p[:, rf.classes_] = rf.predict_proba(x)
    return p


def main():
    a = argparse.ArgumentParser()
    a.add_argument('split')
    a.add_argument('--data', default=ROOT / 'data', type=Path)
    a.add_argument('--out', default=ROOT / 'results', type=Path)
    a.add_argument('--seeds', type=int, default=3)
    a = a.parse_args()
    d = Marida(a.data)
    s = d.split(a.split)
    px = {k: d.pixels(v) for k, v in s.items()}
    mean = np.nanmean(px['train'][0], 0)
    out = a.out / a.split
    out.mkdir(parents=True, exist_ok=True)
    for kind in FEATURES:
        f = {k: features(v[0], mean, kind) for k, v in px.items()}
        _, y, w, _ = px['train']
        log = []
        for leaf in LEAF:
            p = proba(fit(f['train'], y, w, leaf, 0), f['val'])
            log.append({'leaf': leaf, 'val_macro_f1': evaluate(px['val'][1], p, px['val'][3])[0]['macro_f1']})
        leaf = max(log, key=lambda t: t['val_macro_f1'])['leaf']
        for seed in range(a.seeds):
            t = time.time()
            rf = fit(f['train'], y, w, leaf, seed)
            seconds = round(time.time() - t, 1)
            val, prob = proba(rf, f['val']), proba(rf, f['test'])
            res, cms = evaluate(px['test'][1], prob, px['test'][3])
            name = f'forest_{kind}_s{seed}'
            np.savez_compressed(out / f'{name}.npz', prob=prob.astype(np.float16), val_prob=val.astype(np.float16), cms=cms)
            (out / f'{name}.json').write_text(json.dumps({'method': f'forest_{kind}', 'leaf': leaf, 'seed': seed,
                                                          'seconds': seconds, 'test': res, 'trials': log}, indent=1))
            print(a.split, name, f'leaf={leaf}', {k: round(v, 3) for k, v in res.items()}, f'{seconds}s', flush=True)


if __name__ == '__main__':
    main()
