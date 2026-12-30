"""Turn the scenes of MADOS that are not in MARIDA into extra training patches.

python mados.py            # data/mados/MADOS.zip -> data/mados/extra.npy + extra.npz

All 63 MARIDA scenes are also in MADOS, so only the scenes listed in mados_new_scenes.txt may be used for training.
"""
import io, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import tifffile
from data import IGNORE, ROOT

BANDS = [(60, (442, 443)), (10, (492,)), (10, (559, 560)), (10, (665,)), (20, (704,)), (20, (739, 740)), (20, (780, 783)),
         (10, (833,)), (20, (864, 865)), (20, (1610, 1614)), (20, (2186, 2202))]        # same order as MARIDA
# MADOS class -> our class. Oil spill, platform, jellyfish and sea snot do not exist in MARIDA and stay unlabelled.
CLASS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10, 12: 6}
WORKERS = 4


def crop(z, names, label_name):
    """One 240 x 240 crop as 11 bands (coarse bands repeated to 10 m), labels and confidence."""
    scene, number = re.search(r'(Scene_\d+)/10/.*_cl_(\d+)\.tif$', label_name).groups()
    read = lambda n: tifffile.imread(io.BytesIO(z.read(n)))
    bands = []
    for size, waves in BANDS:
        path = next(p for w in waves if (p := f'MADOS/{scene}/{size}/{scene}_L2R_rhorc_{w}_{number}.tif') in names)
        k = size // 10
        bands.append(read(path).repeat(k, 0).repeat(k, 1))
    raw = read(label_name)
    labels = np.full(raw.shape, IGNORE, np.uint8)
    for theirs, ours in CLASS.items():
        labels[raw == theirs] = ours
    return np.stack(bands).astype(np.float16), labels, read(label_name.replace('_cl_', '_conf_'))


def job(a):
    path, scenes, k = a
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        todo = sorted(n for n in names if re.search(r'/10/.*_cl_\d+\.tif$', n) and int(n.split('/')[1][6:]) in scenes)
        return [(i, todo[i].split('/')[1], *crop(z, names, todo[i])) for i in range(k, len(todo), WORKERS)]


def main(folder):
    new = set(np.loadtxt(ROOT / 'mados_new_scenes.txt', int).tolist())
    with ProcessPoolExecutor(WORKERS) as pool:
        out = sorted((t for l in pool.map(job, [(folder / 'MADOS.zip', new, k) for k in range(WORKERS)]) for t in l), key=lambda t: t[0])
    pad = ((0, 16), (0, 16))                              # 240 -> 256: mirror the image, leave the border unlabelled
    np.save(folder / 'extra.npy', np.stack([np.pad(t[2], ((0, 0), *pad), 'reflect') for t in out]))
    np.savez_compressed(folder / 'extra.npz', scenes=np.array(['mados_' + t[1][6:] for t in out]),
                        labels=np.stack([np.pad(t[3], pad, constant_values=IGNORE) for t in out]),
                        conf=np.stack([np.pad(t[4], pad) for t in out]))
    print(len(out), 'patches,', len({t[1] for t in out}), 'scenes')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/mados')
