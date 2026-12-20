"""Revision 1 (R1.8, R2.6-J): probe audits.
(1) Out-of-fold style predictions of the ridge style probe at the nc_1 best style layer (last token) -> rq6 baseline J.
(2) Random-label control: probe on permuted years / styles (same folds) at the best layers.
(3) Residual target with fold-wise style medians (training artists only) instead of all-data medians.
(4) Probe vs generated answer: MAE, R2, bias, error SD, error correlation.
Output: results/rev1/probe_checks__<tag>.csv, probe_style_oof__<tag>.npy
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
P = import_module('31_probe')
ROOT = Path(__file__).resolve().parents[1]
BEST = {'Qwen3-VL-8B-Instruct': dict(year=33, style=27), 'InternVL3-8B-hf': dict(year=27, style=24)}

def oof(X, Y, g, shared=False):
    out = np.zeros(Y.shape); dev = 'cuda'
    Xg = torch.tensor(X, dtype=torch.float32, device=dev); Yg = torch.tensor(Y, dtype=torch.float32, device=dev)
    for tr, te in GroupKFold(5).split(X, Y, g):
        a, b = torch.tensor(tr, device=dev), torch.tensor(te, device=dev)
        mu, sd = Xg[a].mean(0), Xg[a].std(0) + 1e-6
        f = P.ridge_loo_shared if shared else P.ridge_loo
        out[te] = f((Xg[a] - mu) / sd, Yg[a], (Xg[b] - mu) / sd).cpu().numpy()
    return out

def main(tag):
    z = np.load(ROOT / 'results' / 'hidden' / f'{tag}.npz', allow_pickle=True)
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    y = ev.year.values.astype(float); g = ev.artist_slug.values; sty = ev['style'].values
    keys = sorted(np.unique(sty)); ki = {k: i for i, k in enumerate(keys)}; si = np.array([ki[s] for s in sty])
    sc = np.load(ROOT / 'results' / 'scores' / f'{tag}.npz', allow_pickle=True)
    order = list(sc['keys'])
    rng = np.random.default_rng(0); rows = []
    r2 = lambda t, p: 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    # (1) style OOF
    Xs = z['last'][:, BEST[tag]['style'] + 0].astype(np.float32)  # probe csv layer index = hidden index
    OH = np.eye(len(keys))[si] * 2 - 1
    ps = oof(Xs, OH, g, shared=True).argmax(1)
    np.save(ROOT / 'results' / 'rev1' / f'probe_style_oof__{tag}.npy', np.array([order.index(keys[k]) for k in ps]))
    rows.append(dict(check='style probe OOF acc (best layer)', value=(ps == si).mean()))
    ps_r = oof(Xs, np.eye(len(keys))[rng.permutation(si)] * 2 - 1, g, shared=True).argmax(1)
    rows.append(dict(check='style probe, permuted labels', value=(ps_r == si).mean()))
    # (2)-(4) year
    Xy = z['last'][:, BEST[tag]['year']].astype(np.float32)
    py = oof(Xy, y[:, None], g)[:, 0]
    rows += [dict(check='year probe MAE', value=np.abs(py - y).mean()), dict(check='year probe R2', value=r2(y, py))]
    pyr = oof(Xy, rng.permutation(y)[:, None], g)[:, 0]
    rows += [dict(check='year probe permuted-label MAE (vs true y)', value=np.abs(pyr - y).mean()),
             dict(check='year probe permuted-label R2 (vs true y)', value=r2(y, pyr))]
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index).values.astype(float)
    ok = ~np.isnan(gen)
    eg, ep = gen[ok] - y[ok], py[ok] - y[ok]
    rows += [dict(check='generated MAE', value=np.abs(eg).mean()), dict(check='generated R2', value=r2(y[ok], gen[ok])),
             dict(check='probe bias (mean signed error)', value=ep.mean()), dict(check='generated bias', value=eg.mean()),
             dict(check='probe error SD', value=ep.std()), dict(check='generated error SD', value=eg.std()),
             dict(check='corr(probe error, generated error)', value=np.corrcoef(ep, eg)[0, 1]),
             dict(check='corr(probe pred, generated pred)', value=np.corrcoef(py[ok], gen[ok])[0, 1]),
             dict(check='MAE of avg(probe, generated)', value=np.abs((py[ok] + gen[ok]) / 2 - y[ok]).mean()),
             dict(check='share |probe err| < |generated err|', value=(np.abs(ep) < np.abs(eg)).mean())]
    # (3) residual with fold-wise medians from training artists only
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet'); pool = meta[meta.year.notna() & ~meta.file.isin(set(ev.index))]
    res = np.zeros(len(y)); pr = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(y, y, g):
        rd = pool[~pool.artist_slug.isin(set(g[te]))]; medk = rd.groupby('style').year.median()
        res[te] = y[te] - medk.reindex(sty[te]).values
        res[tr] = y[tr] - medk.reindex(sty[tr]).values  # targets for training use the same training-only medians
        X = torch.tensor(Xy, device='cuda'); a, b = torch.tensor(tr, device='cuda'), torch.tensor(te, device='cuda')
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-6
        pr[te] = P.ridge_loo((X[a] - mu) / sd, torch.tensor(res[tr][:, None], dtype=torch.float32, device='cuda'), (X[b] - mu) / sd)[:, 0].cpu().numpy()
        res_te = y[te] - medk.reindex(sty[te]).values; res[te] = res_te
    rows += [dict(check='within-style residual R2 (train-fold medians, best year layer)', value=r2(res, pr)),
             dict(check='within-style residual corr (train-fold medians)', value=np.corrcoef(res, pr)[0, 1])]
    out = pd.DataFrame(rows); out.insert(0, 'model', tag)
    out.to_csv(ROOT / 'results' / 'rev1' / f'probe_checks__{tag}.csv', index=False); print(out.round(3).to_string())

if __name__ == '__main__':
    main(sys.argv[1])
