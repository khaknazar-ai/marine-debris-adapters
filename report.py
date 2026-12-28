"""Collect all runs into results/summary.md and results/summary.json."""
import json
from pathlib import Path
import numpy as np
from data import ROOT
from metrics import bootstrap, from_confusion

SPLITS = {'official': 'Official test', 'central_america': 'Central America', 'hispaniola': 'Hispaniola', 'other': 'Other places'}
NAMES = {'forest_bands': 'Random forest, bands', 'forest_bands_indices': 'Random forest, bands + indices',
         'pixel_head': 'Small head, no encoder', 'unet': 'U-Net from scratch', 'frozen': 'Frozen encoder + head',
         'lora_first4': 'LoRA, blocks 1-4', 'lora_middle4': 'LoRA, blocks 5-8', 'lora_last4': 'LoRA, blocks 9-12',
         'lora_all12': 'LoRA, all 12 blocks', 'full': 'Full fine-tuning'}
METRICS = {'iou': 'Marine Debris IoU', 'ap': 'Marine Debris average precision', 'macro_f1': 'Macro-F1'}


def load(out=ROOT / 'results'):
    runs = {}
    for s in SPLITS:
        for m in NAMES:
            js = sorted(Path(out, s).glob(f'{m}_s[0-9].json'))
            if js:
                runs[s, m] = {'test': [json.loads(j.read_text())['test'] for j in js],
                              'info': json.loads(js[0].read_text()),
                              'cms': np.stack([np.load(j.with_suffix('.npz'))['cms'] for j in js])}
    return runs


def region_means(runs, keys, metric, n=5000, drop=None):
    """Mean of the three held-out regions: score per model and bootstrap draws (scenes resampled inside each region).
    `drop` leaves out the pixels of one true class."""
    rng, point, draws = np.random.default_rng(0), dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    regions = [s for s in SPLITS if s != 'official']
    for s in regions:
        k = runs[s, keys[0]]['cms'].shape[1]
        w = rng.multinomial(k, np.full(k, 1 / k), size=n)
        for m in keys:
            cms = runs[s, m]['cms'].copy()
            if drop is not None:
                cms[:, :, drop] = 0
            point[m] += np.mean([from_confusion(c.sum(0))[metric] for c in cms]) / len(regions)
            draws[m] = draws[m] + np.mean([from_confusion(np.einsum('bs,sij->bij', w, c))[metric] for c in cms], 0) / len(regions)
    return point, draws


def main():
    runs = load()
    lines, summary = [], {}
    for key, title in METRICS.items():
        lines += [f'### {title}', '', '| Model | ' + ' | '.join(SPLITS.values()) + ' |', '|---|' + '---:|' * len(SPLITS)]
        for m, name in NAMES.items():
            cells = []
            for s in SPLITS:
                r = runs.get((s, m))
                if r is None:
                    cells.append('')
                    continue
                v = np.array([t[key] for t in r['test']])
                e = summary.setdefault(s, {}).setdefault(m, {'seeds': len(v)})
                e[key], e[key + '_seeds'] = float(v.mean()), v.tolist()
                if key == 'ap':
                    cells.append(f'{v.mean():.2f}')
                else:
                    lo, hi = bootstrap(r['cms'], metric=key)
                    e[key + '_ci'] = [lo, hi]
                    cells.append(f'{v.mean():.2f} ({lo:.2f} to {hi:.2f})')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    pairs = [('frozen', 'forest_bands_indices'), ('lora_all12', 'forest_bands_indices'), ('lora_all12', 'frozen'),
             ('full', 'frozen'), ('lora_first4', 'lora_last4'), ('lora_middle4', 'lora_last4'), ('frozen', 'pixel_head')]
    lines += ['### Differences in Marine Debris IoU on the same scenes', '', '| Comparison | ' + ' | '.join(SPLITS.values()) + ' |',
              '|---|' + '---:|' * len(SPLITS)]
    for a, b in pairs:
        cells = []
        for s in SPLITS:
            if (s, a) not in runs or (s, b) not in runs:
                cells.append('')
                continue
            lo, hi = bootstrap(runs[s, a]['cms'], runs[s, b]['cms'])
            d = summary[s][a]['iou'] - summary[s][b]['iou']
            summary[s].setdefault('differences', {})[f'{a} - {b}'] = [d, lo, hi]
            cells.append(f'{d:+.2f} ({lo:+.2f} to {hi:+.2f})')
        lines.append(f'| {NAMES[a]} minus {NAMES[b]} | ' + ' | '.join(cells) + ' |')
    if all((s, m) in runs for s in SPLITS for m in NAMES):
        lines += ['', '### Mean of the three held-out regions', '',
                  '| Model | Debris IoU | minus forest | minus frozen | Macro-F1 | minus forest | minus frozen |', '|---|' + '---:|' * 6]
        res = {k: region_means(runs, list(NAMES), k) for k in ('iou', 'macro_f1')}
        for m, name in NAMES.items():
            cells = []
            for k, (point, draws) in res.items():
                e = summary.setdefault('region_mean', {}).setdefault(m, {})
                e[k] = point[m]
                cells.append(f'{point[m]:.2f}')
                for ref in ('forest_bands_indices', 'frozen'):
                    lo, hi = np.percentile(draws[m] - draws[ref], [2.5, 97.5])
                    e[f'{k} - {ref}'] = [point[m] - point[ref], lo, hi]
                    cells.append('' if m == ref else f'{point[m] - point[ref]:+.2f} ({lo:+.2f} to {hi:+.2f})')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        p, dr = res['iou']
        for a, b in (('full', 'lora_last4'), ('lora_last4', 'lora_first4'), ('lora_last4', 'lora_middle4')):
            lo, hi = np.percentile(dr[a] - dr[b], [2.5, 97.5])
            summary['region_mean'][f'{a} - {b}'] = [p[a] - p[b], lo, hi]
            lines.append(f'\n{NAMES[a]} minus {NAMES[b]}, debris IoU: {p[a] - p[b]:+.3f} ({lo:+.3f} to {hi:+.3f})')
    if 'region_mean' in summary:
        for k in ('iou', 'macro_f1'):
            p, dr = region_means(runs, ['full', 'forest_bands_indices'], k, drop=7)
            lo, hi = np.percentile(dr['full'] - dr['forest_bands_indices'], [2.5, 97.5])
            summary['region_mean'][f'without_sediment_{k}'] = [p['full'], p['forest_bands_indices'], lo, hi]
            lines.append(f'\nWithout sediment-laden water, {k}: full fine-tuning {p["full"]:.2f}, forest '
                         f'{p["forest_bands_indices"]:.2f} (difference {lo:+.2f} to {hi:+.2f})')
    (ROOT / 'results/summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (ROOT / 'results/summary.json').write_text(json.dumps(summary, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
