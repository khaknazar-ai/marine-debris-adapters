"""Checks on synthetic data; no download needed.

python tests/test_core.py                 # everything
python tests/test_core.py core            # one part: core, forest, retrieval, or the name of a neural model
"""
import io, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
import tifffile
import torch
sys.path.insert(0, str(Path(__file__).parents[1]))
import data, forest, retrieval, metrics, models, train


def fake_zip(path):
    rng = np.random.default_rng(0)
    scenes = [f'{d}-1-20_{t}' for t in ('16PCC', '16PDC', '18QYF', '19QDA', '48MXU', '52SDD') for d in range(1, 7)]
    lines = [f'{s}_{k}' for s in scenes for k in range(2)]
    with zipfile.ZipFile(path, 'w') as z:
        def tif(name, a):
            b = io.BytesIO(); tifffile.imwrite(b, a.astype(np.float32)); z.writestr(name, b.getvalue())
        for n, l in enumerate(lines):
            cl = np.zeros((256, 256)); img = rng.normal(0.05, 0.01, (256, 256, 11))
            for k in range(1, 16):
                r, c = rng.integers(0, 240, 2); cl[r:r + 12, c:c + 12] = k
            for k in range(1, 16):
                img[cl == k, min(k, 11) - 1 if k < 12 else 6] += 0.1
            img[0, 0, 0] = np.nan
            base = f"patches/S2_{l.rsplit('_', 1)[0]}/S2_{l}"
            tif(base + '.tif', img); tif(base + '_cl.tif', cl); tif(base + '_conf.tif', (cl > 0) * rng.integers(1, 4, cl.shape))
        for i, s in enumerate(('train', 'val', 'test')):
            z.writestr(f'splits/{s}_X.txt', '\n'.join(l for n, l in enumerate(lines) if n // 2 % 3 == i))


def main(parts):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        fake_zip(Path(tmp) / 'MARIDA.zip'); data.build(Path(tmp) / 'MARIDA.zip', tmp); d = data.Marida(tmp)
        assert d.labels[d.labels != 255].max() == 10
        for name in ('official', 'central_america', 'hispaniola', 'other'):
            s = d.split(name); sc = {k: set(d.scenes[v]) for k, v in s.items()}
            assert not (sc['train'] & sc['val'] or sc['train'] & sc['test'] or sc['val'] & sc['test'])
            assert sum(map(len, s.values())) == len(d.patches) and all(map(len, s.values()))
            if name != 'official':
                assert set(d.regions[s['test']]) == {name} and name not in set(d.regions[np.r_[s['train'], s['val']]])
        if 'forest' in parts:
            for name in ('official', 'other'):
                sys.argv = ['forest.py', name, '--data', tmp, '--out', tmp + '/results', '--seeds', '1']
                forest.main()
                r = np.load(Path(tmp) / f'results/{name}/forest_bands_indices_s0.npz')
                assert len(r['prob']) == len(d.pixels(d.split(name)['test'])[1])
                assert metrics.from_confusion(r['cms'].sum(0))['macro_f1'] > .9
        if 'retrieval' in parts:
            assert retrieval.earlier('3-1-20_16PCC', ['1-1-20_16PCC', '3-1-20_16PCC', '4-1-20_16PCC', '1-1-20_16PDC']) == ['1-1-20_16PCC']
            for mod, extra in ((forest, []), (train, ['--weights', 'none', '--methods', 'pixel_head', '--steps', '60'])):
                sys.argv = ['x', 'hispaniola', '--data', tmp, '--out', tmp + '/results', '--seeds', '1', *extra]
                mod.main()
            sys.argv = ['x', 'hispaniola', 'pixel_head', '--data', tmp, '--out', tmp + '/results', '--seeds', '1']
            retrieval.main()
        # metrics against scikit-learn
        from sklearn.metrics import f1_score, jaccard_score
        rng = np.random.default_rng(1); y = rng.integers(0, 11, 5000); p = rng.random((5000, 11)); p[np.arange(5000), y] += .5
        r, cms = metrics.evaluate(y, p, rng.integers(0, 9, 5000).astype(str))
        assert np.isclose(r['iou'], jaccard_score(y == 0, p.argmax(1) == 0)) and np.isclose(r['macro_f1'], f1_score(y, p.argmax(1), average='macro'))
        lo, hi = metrics.bootstrap(cms[None]); assert lo < r['iou'] < hi
        assert np.allclose(metrics.bootstrap(cms[None], cms[None]), 0)
        # adapters: equal size, no effect before training, frozen encoder stays frozen
        n = {}
        for m in models.LORA:
            torch.manual_seed(0); net = models.Segmenter(m, np.zeros(11, 'f'), np.ones(11, 'f'))
            n[m] = sum(q.numel() for k, q in net.named_parameters() if q.requires_grad and k.startswith('encoder'))
        assert len(set(n.values())) == 1, n
        l = models.LoRA(torch.nn.Linear(8, 24), 4); x = torch.randn(3, 8); assert torch.equal(l(x), l.base(x))
        # crops and predictions line up with the labels
        g = train.GpuData(d, d.split('hispaniola'), 'cuda'); assert torch.isfinite(g.x).all()
        x, yy, w = g.crops(torch.tensor([5], device='cuda'), torch.tensor([[10, 20]], device='cuda'))
        assert np.array_equal(yy[0].cpu().numpy(), d.labels[5, 10:74, 20:84])
        assert np.allclose(x[0, 3].cpu().numpy(), d.images[5, 3, 10:74, 20:84])
        class Oracle(torch.nn.Module):                      # reads the class from the planted band
            def forward(self, x): return (x - x.mean((2, 3), keepdim=True)) * 100
        px = d.pixels(g.split['test']); acc = (train.predict(Oracle(), g, g.split['test']).argmax(1) == px[1]).mean(); assert acc > .98, acc
        t = {k: (d.pixels(g.split[k])[1], d.pixels(g.split[k])[3]) for k in ('val', 'test')}
        for m in [m for m in models.METHODS if m in parts]:
            net, info = train.run(m, train.rates(m)[1], 0, g, t, 150, None, every=75)
            r = metrics.evaluate(t['test'][0], train.predict(net, g, g.split['test']), t['test'][1])[0]
            print(f'{m:13}', {k: round(v, 3) for k, v in r.items()}, info['encoder_params'], info['trainable_params'], info['seconds'])
            assert r['macro_f1'] > .8, m
    print('all checks passed')


if __name__ == '__main__':
    main(sys.argv[1:] or ['core', 'forest', 'retrieval', *models.METHODS])
