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
import data, forest, losses, retrieval, metrics, models, train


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
        # indices match the forest, attention and its control have about the same size, weights over sources sum to one
        z = np.random.default_rng(2).uniform(.01, .3, (50, 11)).astype('f')
        assert np.allclose(models.spectral_indices(torch.tensor(z)[:, :, None, None])[:, :, 0, 0].numpy(), forest.indices(z), atol=1e-4)
        size = [sum(q.numel() for q in f(64).parameters()) for f in (models.SourceAttention, models.Mix)]; assert abs(size[0] / size[1] - 1) < .01, size
        att = models.SourceAttention(64)([torch.randn(2, 64, 5, 5) for _ in range(3)], details=True)[1]; assert torch.allclose(att.sum(1), torch.ones(2, 4, 5, 5))
        # overlap losses: zero when perfect, high when wrong, blind to unlabelled pixels; Lovasz equals 1 - IoU for hard answers
        y = torch.tensor([1, 1, 1, 0, 0, 0, 0, 1]).bool(); hard = torch.tensor([1., 1, 0, 1, 0, 0, 0, 0]); w = torch.tensor([1., 1, 1, 1, 1, 1, 1, 0])
        for f in (losses.dice, losses.lovasz): assert f(y.float(), y, w) < 1e-6 and f(1 - y.float(), y, w) > .7 and f(hard, y, w) == f(torch.where(w > 0, hard, 1.), y, w)
        assert abs(losses.lovasz(hard, y, w) - (1 - 2 / 4)) < 1e-6
        p = torch.full((8,), .5, requires_grad=True); (losses.lovasz(p, y, w) + losses.dice(p, y, w)).backward(); assert (p.grad[y & (w > 0)] < 0).all() and p.grad[7] == 0
        # entmax: sums to one, keeps order, drops weak entries, equals the solution of its definition found by bisection
        z = torch.randn(500, 3, dtype=torch.double) * 3; a = losses.entmax15(z, 1); lo, hi = z.max(1).values / 2 - 1, z.max(1).values / 2
        for _ in range(60): mid = (lo + hi) / 2; big = ((z / 2 - mid[:, None]).clamp(min=0) ** 2).sum(1) > 1; lo, hi = torch.where(big, mid, lo), torch.where(big, hi, mid)
        assert torch.allclose(a, (z / 2 - lo[:, None]).clamp(min=0) ** 2, atol=1e-8) and torch.allclose(a.sum(1), torch.ones(500, dtype=torch.double)) and (a == 0).any()
        assert torch.autograd.gradcheck(lambda t: losses.entmax15(t, 1), (z[:20].clone().requires_grad_(),))
        # background: brightening the whole window does not change the added bands, brightening one pixel does
        torch.manual_seed(0); st = np.full(8, -1, 'f'), np.full(8, 1, 'f'), np.zeros(8, 'f'), np.ones(8, 'f')
        net = models.Segmenter('full_indices_background', np.zeros(11, 'f'), np.ones(11, 'f'), index_stats=st).eval(); seen = []
        net.index.register_forward_pre_hook(lambda m, i: seen.append(i[0][:, 8:])); x = torch.rand(1, 11, 64, 64); spot = x.clone(); spot[0, :, 5, 5] += .5
        for t in (x, x + .1, spot): net(t)
        assert seen[0].shape[1] == 11 and torch.allclose(seen[0], seen[1], atol=1e-5) and abs((seen[2] - seen[0])[0, :, 5, 5].mean() - .5) < .02
        # other attention formulas: equal to the pretrained model at the start, different after a nudge, every new part gets a gradient
        import attention
        make = lambda: (torch.manual_seed(0), models.Segmenter('full', np.zeros(11, 'f'), np.ones(11, 'f')))[1].eval()
        f = torch.rand(2, 13, 224, 224); base = make().encoder.forward_features(f)
        for k in attention.FORMULAS + attention.SATELLITE + [*attention.LOOPS, *attention.EXPERTS]:
            net = attention.adapt(make(), k).train(); attention.set_progress(net, .5); t = net.encoder.forward_features(f)
            assert torch.allclose(t[..., -384:], base, atol=2e-4), k
            t = net.encoder.forward_features(f); (t * torch.randn_like(t)).sum().backward()
            new = {n: p for n, p in net.named_parameters() if 'extra' in n}; assert new and all(p.grad is not None for p in new.values()), k
            if k == 'moe':
                z = net.encoder.blocks[0].mlp.share; assert ((z > 0).sum(-1) == 2).all() and torch.allclose(z.sum(-1), torch.ones(z.shape[:2]))
            if k in attention.EXPERTS: assert all(p.grad.abs().sum() > 0 for n, p in new.items() if 'up' in n), k      # the rest wakes up after the first step
            elif k != 'dex': assert all(p.grad.abs().sum() > 0 for p in new.values()), k
            with torch.no_grad(): [p.add_(.05 * torch.randn_like(p)) for p in new.values()]
            assert not torch.allclose(net.encoder.forward_features(f), t, atol=1e-3), k
            if k == 'dex': assert all(b.attn.chosen.sum() == 3 for b in net.encoder.blocks)
        # sizes: 224 keeps the model as it was, 320 gives 20 x 20 cells, windows of 32 and 128 pixels keep their size
        net = make(); x = torch.rand(1, 11, 64, 64); a = net(x); assert torch.equal(net.resize(224)(x), a)
        seen = []; net.resize(320).tokens.register_forward_pre_hook(lambda m, i: seen.append(i[0].shape)); assert net(x).shape == (1, 11, 64, 64) and seen[0][-2:] == (20, 20)
        for c in (32, 128): assert make()(torch.rand(1, 11, c, c)).shape == (1, 11, c, c)
        # veto: harmless when switched off, removes a cell when it says so, learns from both kinds of labels
        torch.manual_seed(0); net = models.Segmenter('full_veto_both', np.zeros(11, 'f'), np.ones(11, 'f')).eval(); x = torch.rand(2, 11, 64, 64)
        base = net.encoder.forward_features(f := torch.rand(2, 13, 224, 224)); net.veto.net[-1].bias.data.fill_(-30.)
        assert torch.allclose(net.encode(f), base, atol=1e-4)
        v = torch.full((1, 196), -30.); v[0, 7] = 30.; share = net.veto.damp(v).softmax(1)[0]; assert share[7] < .03 * share[8]
        net.veto.net[-1].bias.data.fill_(-3.); y = torch.full((2, 64, 64), 255); y[0, :8] = 0; y[1, :8] = 6
        out = net(x); (out.mean() + models.veto_loss(net.veto_map, y, torch.ones(2, 64, 64))).backward()
        assert out.shape == (2, 11, 64, 64) and net.veto.net[-1].weight.grad.abs().sum() > 0 and net.encoder.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
        good, bad = (models.veto_loss(torch.where(y == 0, -s, s), y, torch.ones(2, 64, 64)) for s in (torch.tensor(5.), torch.tensor(-5.))); assert good < .01 < 4 < bad
        torch.manual_seed(0); idle = models.Segmenter('full_veto_unused', np.zeros(11, 'f'), np.ones(11, 'f')).eval(); idle.veto.net[-1].bias.data.fill_(5.)
        assert torch.allclose(idle.encode(f), idle.encoder.forward_features(f), atol=1e-5)      # the control never uses its map
        models.veto_loss((idle(x), idle.veto_map)[1], y, torch.ones(2, 64, 64)).backward(); assert idle.veto.net[-1].weight.grad.abs().sum() > 0
        # experts by water type: types are found again, no effect before training, the right expert speaks, the control never picks
        import watertypes
        torch.manual_seed(0); level = [.01, .03, .1, .4]; x = torch.stack([torch.rand(11, 256, 256) * .002 + v for v in level for _ in range(3)])
        x[0, :, :60, :60] = .5; stats = watertypes.find_types(x, range(12)); assert (np.diff(stats[2].mean(1)) > 0).all()
        e, same = (watertypes.WaterExperts(stats, b, inputs=8) for b in (True, False)); crops = torch.stack([x[3 * k + 1, :, :64, :64] for k in range(4)])
        assert e.weights(crops).argmax(1).tolist() == [0, 1, 2, 3] and torch.allclose(e.weights(crops).sum(1), torch.ones(4)) and (same.weights(crops) == .25).all()
        assert sum(p.numel() for p in e.parameters()) == sum(p.numel() for p in same.parameters()); h = torch.randn(4, 8, 64, 64)
        assert (e(crops, h) == 0).all(); e.experts[2][-1].bias.data.fill_(1.); out = e(crops, h).mean((1, 2, 3)); assert out.argmax() == 2 and out[0] < .1 < .5 < out[2], out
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
        for m in [m for m in [*models.METHODS, *models.ROUND2, *models.VETO, "full_indices_attention_lovasz", "full_indices_attention_near", "full_indices_attention_near_lovasz", "full_indices_attention_watertypes", "full_indices_attention_equalexperts"] if m in parts]:
            net, info = train.run(m, train.rates(m)[1], 0, g, t, 150, None, every=75)
            r = metrics.evaluate(t['test'][0], train.predict(net, g, g.split['test']), t['test'][1])[0]
            print(f'{m:13}', {k: round(v, 3) for k, v in r.items()}, info['encoder_params'], info['trainable_params'], info['seconds'])
            assert r['macro_f1'] > .8, m
    print('all checks passed')


if __name__ == '__main__':
    main(sys.argv[1:] or ['core', 'forest', 'retrieval', *models.METHODS, *models.ROUND2, *models.VETO])
