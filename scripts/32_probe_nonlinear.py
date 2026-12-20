"""RQ4 follow-up: is the weak within-style dating a limitation of the LINEAR probe?

Same artist-disjoint GroupKFold(5) as 31_probe.py. For selected layers we fit
  ridge (reference, from 31_probe), MLP (1 hidden layer, L1 loss, early stopping on an artist-disjoint
  inner split), and kNN (cosine, k=20) regressors; targets: year and within-style residual.
Also reports how much within-style signal the GENERATED year carries (gen year - true style median).
Output: results/probe_nl__<tag>.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
P31 = import_module('31_probe')
ROOT = Path(__file__).resolve().parents[1]
dev = 'cuda'

def mlp_fit_predict(Xtr, ytr, Xte, groups, seed=0):
    torch.manual_seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(Xtr.cpu(), groups=groups))
    ym, ys = ytr.mean(), ytr.std()
    yt = (ytr - ym) / ys
    d = Xtr.shape[1]
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(d, 512), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(512, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    tr_t = torch.tensor(tr, device=dev); va_t = torch.tensor(va, device=dev)
    best, best_state, bad = 1e9, None, 0
    for ep in range(300):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = torch.nn.functional.smooth_l1_loss(net(Xtr[idx]).squeeze(1), yt[idx], beta=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = (net(Xtr[va_t]).squeeze(1) - yt[va_t]).abs().mean().item()
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        return net(Xte).squeeze(1) * ys + ym

def knn_predict(Xtr, ytr, Xte, k=20):
    a = torch.nn.functional.normalize(Xtr, dim=1); b = torch.nn.functional.normalize(Xte, dim=1)
    idx = (b @ a.T).topk(k, dim=1).indices
    return ytr[idx].median(1).values

def main(mtag, layers_last, layers_img):
    z = np.load(ROOT / 'results' / 'hidden' / f'{mtag}.npz', allow_pickle=True)
    gt = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    year = gt.year.values.astype(float)
    smed = gt['style'].map(st['median']).values
    resid = year - smed
    groups = gt.artist_slug.values
    r2 = lambda t, p: 1 - ((t - p)**2).sum() / ((t - t.mean())**2).sum()
    rows = []
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{mtag}__year__full.jsonl', lines=True).set_index('file').loc[z['files'], 'pred'].values.astype(float)
    ok = ~np.isnan(gen)
    gr = gen - smed
    rows.append(dict(pos='generated', layer=-1, method='answer', year_mae=np.abs(gen - year)[ok].mean(),
                     year_r2=r2(year[ok], gen[ok]), resid_r2=r2(resid[ok], gr[ok]),
                     resid_corr=np.corrcoef(resid[ok], gr[ok])[0, 1]))
    print(rows[-1], flush=True)
    jobs = [('last', L) for L in layers_last] + [('img', L) for L in layers_img]
    for pos, L in jobs:
        X = torch.tensor(z[pos][:, L].astype(np.float32), device=dev)
        preds = {m: np.zeros((len(year), 2)) for m in ['ridge', 'mlp', 'knn']}
        T = torch.tensor(np.stack([year, resid], 1), dtype=torch.float32, device=dev)
        for tr, te in GroupKFold(5).split(year, year, groups):
            trt, tet = torch.tensor(tr, device=dev), torch.tensor(te, device=dev)
            mu, sd = X[trt].mean(0), X[trt].std(0) + 1e-6
            Xtr, Xte = (X[trt] - mu) / sd, (X[tet] - mu) / sd
            preds['ridge'][te] = P31.ridge_loo(Xtr, T[trt], Xte).cpu().numpy()
            for j in range(2):
                preds['mlp'][te, j] = mlp_fit_predict(Xtr, T[trt, j], Xte, groups[tr]).cpu().numpy()
                preds['knn'][te, j] = knn_predict(Xtr, T[trt, j], Xte).cpu().numpy()
        for m, p in preds.items():
            rows.append(dict(pos=pos, layer=L, method=m, year_mae=np.abs(p[:, 0] - year).mean(), year_r2=r2(year, p[:, 0]),
                             resid_r2=r2(resid, p[:, 1]), resid_corr=np.corrcoef(resid, p[:, 1])[0, 1]))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    out = ROOT / 'results' / f'probe_nl__{mtag}.csv'
    pd.DataFrame(rows).round(4).to_csv(out, index=False); print('saved', out)

if __name__ == '__main__':
    tag = sys.argv[1]
    ll = [int(x) for x in sys.argv[2].split(',')]; li = [int(x) for x in sys.argv[3].split(',')]
    main(tag, ll, li)
