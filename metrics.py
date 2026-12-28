"""Scores on labelled pixels. Intervals resample whole scenes, because pixels of one scene are not independent."""
import numpy as np
from sklearn.metrics import average_precision_score


def scene_confusion(y, pred, scenes, n=11):
    """One confusion matrix (true class, predicted class) per scene."""
    names, s = np.unique(scenes, return_inverse=True)
    flat = np.bincount(s * n * n + y.astype(int) * n + pred.astype(int), minlength=len(names) * n * n)
    return names, flat.reshape(len(names), n, n)


def from_confusion(cm):
    """Debris IoU and F1, and macro-F1 over the classes that occur in the reference labels."""
    cm = np.asarray(cm, float)
    tp = np.einsum('...ii->...i', cm)
    true, pred = cm.sum(-1), cm.sum(-2)
    with np.errstate(all='ignore'):
        iou = tp / (true + pred - tp)
        f1 = 2 * tp / (true + pred)
    present = true > 0
    macro = np.where(present, np.nan_to_num(f1), 0).sum(-1) / np.maximum(present.sum(-1), 1)
    return {'iou': np.nan_to_num(iou[..., 0]), 'f1': np.nan_to_num(f1[..., 0]), 'macro_f1': macro}


def evaluate(y, prob, scenes):
    names, cms = scene_confusion(y, prob.argmax(1), scenes, prob.shape[1])
    out = {k: float(v) for k, v in from_confusion(cms.sum(0)).items()}
    out['ap'] = float(average_precision_score(y == 0, prob[:, 0])) if (y == 0).any() else float('nan')
    return out, cms


def bootstrap(cms_a, cms_b=None, metric='iou', n=5000, seed=0):
    """95% interval of a score, or of the difference a - b on the same scenes. Inputs: runs x scenes x C x C."""
    k = cms_a.shape[1]
    w = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=n)

    def score(cms):
        return np.mean([from_confusion(np.einsum('bs,sij->bij', w, c))[metric] for c in cms], 0)
    d = score(cms_a) - (score(cms_b) if cms_b is not None else 0)
    return tuple(float(v) for v in np.percentile(d, [2.5, 97.5]))
