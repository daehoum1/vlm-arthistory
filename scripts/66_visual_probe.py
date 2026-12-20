"""Revision 1 (R1.7): artist-disjoint ridge probes (same protocol as 31_probe.py) on richer visual read-outs.
Feature sets per layer: LM image tokens mean (results/hidden), max, std, mean+std (2d dims); vision-encoder blocks mean,
max, mean+max; last prompt token (reference). Targets: year (MAE, R2), within-style residual (R2), style (acc).
Output: results/rev1/visual_probe__<tag>.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
P = import_module('31_probe')
ROOT = Path(__file__).resolve().parents[1]

def main(tag, step=2):
    z = np.load(ROOT / 'results' / 'hidden' / f'{tag}.npz', allow_pickle=True)
    v = np.load(ROOT / 'results' / 'hidden' / f'{tag}__visual.npz', allow_pickle=True)
    assert (z['files'] == v['files']).all()
    gt = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    year = gt.year.values.astype(float); resid = year - gt['style'].map(st['median']).values
    classes = sorted(gt['style'].unique()); ci = {c: i for i, c in enumerate(classes)}; si = gt['style'].map(ci).values
    groups = gt.artist_slug.values
    r2 = lambda t, p: 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    IMG, LAST, LMX, LSD, VMN, VMX = z['img'], z['last'], v['lm_max'], v['lm_std'], v['vis_mean'], v['vis_max']  # load once
    sets = []
    nL = IMG.shape[1]
    for L in list(range(0, nL, step)) + ([nL - 1] if (nL - 1) % step else []):
        sets += [('lm_img_mean', L, IMG[:, L]), ('lm_img_max', L, LMX[:, L]), ('lm_img_std', L, LSD[:, L]),
                 ('lm_img_mean+std', L, np.hstack([IMG[:, L], LSD[:, L]])), ('last_token', L, LAST[:, L])]
    nV = VMN.shape[1]
    for L in range(0, nV, 2):
        sets += [('vis_mean', L, VMN[:, L]), ('vis_max', L, VMX[:, L]),
                 ('vis_mean+max', L, np.hstack([VMN[:, L], VMX[:, L]]))]
    rows = []
    for name, L, X in sets:
        X = np.nan_to_num(X.astype(np.float32))
        py, pr, ps = P.cv_probe(X, year, resid, si, groups, len(classes))
        rows.append(dict(model=tag, features=name, layer=L, dim=X.shape[1], year_mae=np.abs(py - year).mean(), year_r2=r2(year, py),
                         resid_r2=r2(resid, pr), style_acc=(ps == si).mean()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'rev1' / f'visual_probe__{tag}.csv', index=False)

if __name__ == '__main__':
    main(sys.argv[1])

def external_reference():
    """Same probe protocol on frozen SigLIP/CLIP image embeddings of the same 5,580 images (reference)."""
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file'); st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    year = ev.year.values.astype(float); resid = year - ev['style'].map(st['median']).values
    cl = sorted(ev['style'].unique()); si = ev['style'].map({c: i for i, c in enumerate(cl)}).values; g = ev.artist_slug.values
    r2 = lambda t, p: 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum(); rows = []
    for f in ['siglip_so400m', 'clip_l14']:
        z = np.load(ROOT / 'results' / 'enc' / f'{f}.npz', allow_pickle=True)
        X = pd.DataFrame(z['X'].astype(np.float32), index=z['files']).loc[ev.index].values
        py, pr, ps = P.cv_probe(X, year, resid, si, g, len(cl))
        rows.append(dict(features=f, dim=X.shape[1], year_mae=np.abs(py - year).mean(), year_r2=r2(year, py), resid_r2=r2(resid, pr), style_acc=(ps == si).mean()))
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'rev1' / 'visual_probe__external.csv', index=False); print(rows)
