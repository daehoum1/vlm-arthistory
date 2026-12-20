"""Layer-wise linear probes on extracted hidden states (RQ4).

Artist-disjoint 5-fold GroupKFold (groups = artist); features standardised on the training folds.
Ridge regression solved in closed form on GPU via SVD. Alpha is chosen per target on the training folds only, by
leave-one-out (GCV-style closed form); evaluation is always on held-out artists.
Targets per layer and position (last token / image-token mean):
  year   : ridge regression -> MAE (years), R2
  resid  : year minus the TRUE style's median year (within-style dating) -> R2, MAE
  style  : one-vs-all ridge on one-hot labels (= RidgeClassifier) -> accuracy
Output: results/probe__<model_tag>.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = torch.logspace(0, 5, 11, dtype=torch.float32)

def ridge_loo(Xtr, Ytr, Xte):
    """Xtr [n,d], Ytr [n,k] (centred inside). Returns test predictions with alpha chosen per target group by LOO."""
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    X, Y = Xtr - xm, Ytr - ym
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    UtY = U.T @ Y
    best, best_err = None, None
    for a in ALPHAS.to(X.device):
        f = S**2 / (S**2 + a)
        Yhat = U @ (f[:, None] * UtY)
        h = (U**2 * f).sum(1)  # leverage
        loo = ((Y - Yhat) / (1 - h)[:, None])**2
        err = loo.mean(0)  # per target
        if best is None:
            best, best_err = torch.full_like(err, a), err
        else:
            better = err < best_err
            best = torch.where(better, a, best); best_err = torch.where(better, err, best_err)
    # one-hot targets (k>2) share a single alpha (sum of errors), as RidgeClassifierCV does
    coef = []
    for j in range(Y.shape[1]):
        f = S / (S**2 + best[j])
        coef.append(Vt.T @ (f * UtY[:, j]))
    W = torch.stack(coef, 1)
    return (Xte - xm) @ W + ym

def cv_probe(X, year, resid, style_idx, groups, n_cls):
    dev = 'cuda'
    Pyr = np.zeros((len(year), 2)); Pst = np.zeros(len(year), dtype=int)
    T = torch.tensor(np.stack([year, resid], 1), dtype=torch.float32, device=dev)
    OH = torch.nn.functional.one_hot(torch.tensor(style_idx, device=dev), n_cls).float() * 2 - 1
    Xg = torch.tensor(X, dtype=torch.float32, device=dev)
    for tr, te in GroupKFold(5).split(X, year, groups):
        tr_t, te_t = torch.tensor(tr, device=dev), torch.tensor(te, device=dev)
        mu, sd = Xg[tr_t].mean(0), Xg[tr_t].std(0) + 1e-6
        Xtr, Xte = (Xg[tr_t] - mu) / sd, (Xg[te_t] - mu) / sd
        Pyr[te] = ridge_loo(Xtr, T[tr_t], Xte).cpu().numpy()
        # classifier: one shared alpha chosen by summed LOO error over classes
        P = ridge_loo_shared(Xtr, OH[tr_t], Xte)
        Pst[te] = P.argmax(1).cpu().numpy()
    return Pyr[:, 0], Pyr[:, 1], Pst

def ridge_loo_shared(Xtr, Ytr, Xte):
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    X, Y = Xtr - xm, Ytr - ym
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    UtY = U.T @ Y
    best_a, best_e = None, None
    for a in ALPHAS.to(X.device):
        f = S**2 / (S**2 + a)
        h = (U**2 * f).sum(1)
        e = (((Y - U @ (f[:, None] * UtY)) / (1 - h)[:, None])**2).sum()
        if best_e is None or e < best_e:
            best_a, best_e = a, e
    W = Vt.T @ ((S / (S**2 + best_a))[:, None] * UtY)
    return (Xte - xm) @ W + ym

def main(mtag):
    z = np.load(ROOT / 'results' / 'hidden' / f'{mtag}.npz', allow_pickle=True)
    gt = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    year = gt.year.values.astype(float)
    resid = year - gt['style'].map(st['median']).values
    classes = sorted(gt['style'].unique()); cidx = {c: i for i, c in enumerate(classes)}
    style_idx = gt['style'].map(cidx).values
    groups = gt.artist_slug.values
    ss_res = lambda t, p: 1 - ((t - p)**2).sum() / ((t - t.mean())**2).sum()
    rows = []
    for pos in ['last', 'img']:
        H = z[pos]
        for L in range(H.shape[1]):
            py, pr, ps = cv_probe(H[:, L].astype(np.float32), year, resid, style_idx, groups, len(classes))
            rows.append(dict(pos=pos, layer=L, year_mae=np.abs(py - year).mean(), year_r2=ss_res(year, py),
                             resid_r2=ss_res(resid, pr), resid_mae=np.abs(pr - resid).mean(),
                             style_acc=(ps == style_idx).mean()))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    out = ROOT / 'results' / f'probe__{mtag}.csv'
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print('saved', out)

if __name__ == '__main__':
    main(sys.argv[1])
