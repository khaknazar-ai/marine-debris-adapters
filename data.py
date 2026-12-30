"""Read MARIDA straight from its zip file and build the splits.

python data.py            # data/MARIDA.zip -> data/cache.npz + data/images.npy
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np
import tifffile

ROOT = Path(__file__).parent
CLASSES = ['Marine Debris', 'Dense Sargassum', 'Sparse Sargassum', 'Natural Organic Material', 'Ship', 'Clouds',
           'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water', 'Shallow Water']
WATER = 7                      # Waves, Cloud Shadows, Wakes and Mixed Water count as Marine Water (as in the paper)
IGNORE = 255
REGIONS = {'central_america': ('16',), 'hispaniola': ('18Q', '19Q')}   # every other tile belongs to 'other'


def region(tile):
    return next((r for r, prefixes in REGIONS.items() if tile.startswith(prefixes)), 'other')


def read_tif(z, name):
    a = tifffile.imread(io.BytesIO(z.read(name)))
    if a.ndim == 3 and a.shape[-1] == 11:          # channels last -> channels first
        a = np.moveaxis(a, -1, 0)
    return a


def build(zip_path, out_dir):
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith('.tif')]
        files = {Path(n).stem: n for n in names}
        patches = sorted(s for s in files if not s.endswith(('_cl', '_conf')))
        official = {}
        for split in ('train', 'val', 'test'):
            path = next(n for n in z.namelist() if n.endswith(f'splits/{split}_X.txt'))
            for line in z.read(path).decode().split():
                official['S2_' + line] = split
        assert set(official) == set(patches), 'split files and patches do not match'
        n = len(patches)
        images = np.lib.format.open_memmap(out_dir / 'images.npy', 'w+', np.float16, (n, 11, 256, 256))
        labels = np.full((n, 256, 256), IGNORE, np.uint8)
        conf = np.zeros((n, 256, 256), np.uint8)
        for i, p in enumerate(patches):
            image = read_tif(z, files[p])
            assert image.shape == (11, 256, 256), (p, image.shape)
            images[i] = image
            c = np.nan_to_num(read_tif(z, files[p + '_cl'])).astype(int).squeeze()
            conf[i] = np.nan_to_num(read_tif(z, files[p + '_conf'])).astype(int).squeeze()
            c[c > 11] = WATER
            labels[i][c > 0] = c[c > 0] - 1
        images.flush()
    scenes = np.array(['_'.join(p.split('_')[1:3]) for p in patches])
    np.savez_compressed(out_dir / 'cache.npz', patches=np.array(patches), scenes=scenes, labels=labels, conf=conf,
                        official=np.array([official[p] for p in patches]))
    print(n, 'patches,', len(set(scenes)), 'scenes,', int((labels != IGNORE).sum()), 'labelled pixels')


class Marida:
    def __init__(self, folder=ROOT / 'data'):
        c = np.load(Path(folder) / 'cache.npz')
        self.images = np.load(Path(folder) / 'images.npy', mmap_mode='r')
        self.patches, self.scenes, self.labels, self.conf, self.official = (
            c[k] for k in ('patches', 'scenes', 'labels', 'conf', 'official'))
        self.tiles = np.array([s.split('_')[1] for s in self.scenes])
        self.regions = np.array([region(t) for t in self.tiles])
        self.extra = np.array([], int)

    def add_training(self, folder):
        """Append patches of another dataset (see mados.py). They only ever join the training part of a split."""
        c, n = np.load(Path(folder) / 'extra.npz'), len(self.labels)
        self.images = np.concatenate([self.images, np.load(Path(folder) / 'extra.npy')])
        self.labels, self.conf, self.scenes = (np.concatenate([getattr(self, k), c[k]]) for k in ('labels', 'conf', 'scenes'))
        self.extra = np.arange(n, len(self.labels))

    def split(self, name):
        """Patch indices for train, val and test. `name` is 'official' or the region that is held out."""
        out = self.own_split(name)
        return {**out, 'train': np.concatenate([out['train'], self.extra])}

    def own_split(self, name):
        if name == 'official':
            return {s: np.flatnonzero(self.official == s) for s in ('train', 'val', 'test')}
        test = self.regions == name
        assert test.any(), name
        val = np.zeros(len(test), bool)
        for r in sorted(set(self.regions[~test])):
            for has_debris in (True, False):       # one scene in five goes to validation, with and without debris
                scenes, labels = self.scenes[:len(test)], self.labels[:len(test)]          # without added patches
                group = [s for s in sorted(set(scenes[self.regions == r])) if (labels[scenes == s] == 0).any() == has_debris]
                np.random.default_rng(0).shuffle(group)
                val |= np.isin(scenes, group[::5])
        return {'train': np.flatnonzero(~test & ~val), 'val': np.flatnonzero(val), 'test': np.flatnonzero(test)}

    def band_stats(self, idx):
        """Band mean and standard deviation over the labelled pixels of the given (training) patches."""
        x = self.pixels(idx)[0].astype(np.float64)
        return np.nanmean(x, 0).astype(np.float32), np.nanstd(x, 0).astype(np.float32)

    def pixels(self, idx):
        """Bands, class, confidence weight and scene of every labelled pixel, in patch, row, column order."""
        xs, ys, ws, ss = [], [], [], []
        for i in idx:
            m = self.labels[i] != IGNORE
            if m.any():
                xs.append(np.asarray(self.images[i])[:, m].T.astype(np.float32))
                ys.append(self.labels[i][m])
                ws.append(1 / np.maximum(self.conf[i][m], 1))
                ss.append(np.repeat(self.scenes[i], m.sum()))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws).astype(np.float32), np.concatenate(ss)


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data'
    build(folder / 'MARIDA.zip', folder)
