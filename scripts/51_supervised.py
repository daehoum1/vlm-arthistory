"""Supervised dating baseline (Schneider & Bell 2026 style): frozen encoder + regressor.
Artist-disjoint GroupKFold(5) over ALL 47,947 dated WikiArt images; each eval-sample image is predicted by
a model trained on the other folds (no image or artist of the test fold is seen). Scored on the 5,580 eval images.
Regressors: ridge (LOO alpha), kNN (cosine, median of k=20), LightGBM quantile (alpha=0.5) on PCA-256.
Output: results/supervised.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
P31 = import_module('31_probe')
ROOT = Path(__file__).resolve().parents[1]

def metrics(y, p, **kw):
    e = np.abs(p - y)
    return dict(**kw, mae=e.mean(), medae=np.median(e), within10=(e <= 10).mean(), within25=(e <= 25).mean(),
                same_century=((y // 100) == (np.round(p) // 100)).mean())

def main(names):
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    rows = []
    for name in names:
        z = np.load(ROOT / 'results' / 'enc' / f'{name}.npz', allow_pickle=True)
        df = meta.set_index('file').loc[z['files']].reset_index()
        X = z['X'].astype(np.float32)
        from sklearn.model_selection import GroupKFold
        ev_pos = pd.Series(np.arange(len(df)), index=df.file).loc[ev.file].values
        y = df.year.values.astype(float); grp = df.artist_slug.values
        P = {m: np.full(len(df), np.nan) for m in ['ridge', 'kNN-20', 'LightGBM-q50']}
        Xt = torch.tensor(X, device='cuda')
        for f, (tr_idx, te_idx) in enumerate(GroupKFold(5).split(X, y, grp)):
            te_idx = np.intersect1d(te_idx, ev_pos); ytr = y[tr_idx]
            print(name, 'fold', f, 'train', len(tr_idx), 'test', len(te_idx), flush=True)
            mu, sd = Xt[tr_idx].mean(0), Xt[tr_idx].std(0) + 1e-6
            Xs = (Xt - mu) / sd
            P['ridge'][te_idx] = P31.ridge_loo(Xs[tr_idx], torch.tensor(ytr[:, None], dtype=torch.float32, device='cuda'), Xs[te_idx])[:, 0].cpu().numpy()
            a_ = torch.nn.functional.normalize(Xt[tr_idx], dim=1); b_ = torch.nn.functional.normalize(Xt[te_idx], dim=1)
            P['kNN-20'][te_idx] = np.median(ytr[(b_ @ a_.T).topk(20, dim=1).indices.cpu().numpy()], 1)
            U, S, V = torch.pca_lowrank(Xs[tr_idx], q=256, center=False)
            g = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=1500, learning_rate=0.05, num_leaves=63,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=20)
            g.fit((Xs[tr_idx] @ V).cpu().numpy(), ytr)
            P['LightGBM-q50'][te_idx] = g.predict((Xs[te_idx] @ V).cpu().numpy())
        yte = y[ev_pos]
        if not rows:
            rows.append(metrics(yte, np.full_like(yte, np.median(y)), enc='-', method='global median'))
        for m, p in P.items():
            rows.append(metrics(yte, p[ev_pos], enc=name, method=m)); print(rows[-1], flush=True)
        np.savez(ROOT / 'results' / 'enc' / f'oof_{name}.npz', files=ev.file.values, **{m: p[ev_pos] for m, p in P.items()})
    pd.DataFrame(rows).round(4).to_csv(ROOT / 'results' / 'supervised.csv', index=False)

if __name__ == '__main__':
    main(sys.argv[1:])
