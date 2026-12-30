"""Follow-up models against plain full fine-tuning: results/followup.md.

Unlike report.py, the intervals resample whole scenes and training runs together.
"""
import numpy as np
from data import ROOT

SPLITS = {'official': 'Official test', 'central_america': 'Central America', 'hispaniola': 'Hispaniola', 'other': 'Other places'}
A = 'full_indices_attention'
NAMES = {'full': 'Full fine-tuning (from the first round)', 'lora_all12_r16': 'LoRA, all 12 blocks, rank 16',
         'full_indices_mix': '+ indices, plain mixing layer', A: '**+ indices, attention over sources**',
         'full_veto_attention': 'Learned map of where not to look, in attention', 'full_veto_both': 'The same map, in attention and output',
         'full_veto_unused': 'Control: the map is learned but not used', A + '_near': 'Attention model, 32 x 32 window',
         A + '_lovasz': 'Attention model + Lovasz loss', A + '_near_lovasz': 'Attention model, 32 x 32 window + Lovasz loss',
         A + '_mados': 'Attention model + 111 MADOS scenes in training', A + '_watertypes': 'Attention model + an expert per water type',
         A + '_equalexperts': 'Control: the same experts, always weighted equally'}
DRAWS = 20000


def scores(c):
    """Debris IoU and macro-F1 (classes that occur in the test set) for confusion matrices ... x 11 x 11."""
    hit = np.diagonal(c, axis1=-2, axis2=-1)
    true, said = c.sum(-1), c.sum(-2)
    f1 = 2 * hit / np.maximum(true + said, 1)
    seen = true > 0
    return hit[..., 0] / np.maximum(true[..., 0] + said[..., 0] - hit[..., 0], 1), (f1 * seen).sum(-1) / np.maximum(seen.sum(-1), 1)


def main():
    """Write the table and return its numbers unrounded."""
    rng, point, draws = np.random.default_rng(0), {}, {}
    for s in SPLITS:
        cms = {m: np.stack([np.load(ROOT / f'results/{s}/{m}_s{i}.npz')['cms'] for i in range(3)]).astype(float) for m in NAMES}
        k = cms['full'].shape[1]
        scenes = rng.multinomial(k, np.full(k, 1 / k), DRAWS)
        for m, c in cms.items():
            point[s, m] = [v.mean() for v in scores(c.sum(1))]
            runs = rng.integers(3, size=(DRAWS, 3))
            draws[s, m] = scores(np.einsum('bs,rsij->brij', scenes, c))[0][np.arange(DRAWS)[:, None], runs].mean(1)
    regions = [s for s in SPLITS if s != 'official']
    mean = {m: np.mean([point[s, m] for s in regions], 0) for m in NAMES}
    spread = {m: np.mean([draws[s, m] for s in regions], 0) for m in NAMES}

    def gain(m, ref):
        lo, hi = np.percentile(spread[m] - spread[ref], [2.5, 97.5])
        return f'{mean[m][0] - mean[ref][0]:+.3f} ({lo:+.3f} to {hi:+.3f})'
    lines = ['### Follow-up models: Marine Debris IoU', '', '| Model | ' + ' | '.join(SPLITS.values()) + ' | Mean of three regions | minus full fine-tuning | minus attention model | Macro-F1, three regions |',
             '|---|' + '---:|' * 8]
    for m, name in NAMES.items():
        lines.append(f'| {name} | ' + ' | '.join(f'{point[s, m][0]:.3f}' for s in SPLITS) + f' | {mean[m][0]:.3f} | '
                     + ('' if m == 'full' else gain(m, 'full')) + ' | ' + ('' if m == A else gain(m, A)) + f' | {mean[m][1]:.3f} |')
    lo, hi = np.percentile(draws['official', A] - draws['official', 'full'], [2.5, 97.5])
    lines += ['', f'Official test, attention model minus full fine-tuning: {point["official", A][0] - point["official", "full"][0]:+.3f} ({lo:+.3f} to {hi:+.3f})']
    (ROOT / 'results/followup.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    return point, mean, spread


if __name__ == '__main__':
    main()
