"""What is left about the year in the last-token state after removing a direction? (WikiArt 5,580, artist-disjoint folds)
For each removal layer: ridge, MLP and cosine-kNN year probes on the raw state, on the state without u (time), without PC1,
without the orthogonal control, without the rank-6 period subspace, and an isotonic read-out of the single coordinate z.
Output: results/agg/offline_probes__<tag>.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
from importlib import import_module
from sklearn.isotonic import IsotonicRegression
P31, P32 = import_module('31_probe'), import_module('32_probe_nonlinear')
tag = sys.argv[1]; RL = MODELS[tag][2]
z = np.load(P / 'results/hidden' / f'{tag}.npz', allow_pickle=True); D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True)
ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[z['files']]; y = ev.year.values.astype(np.float32); g = ev.artist_slug.values; fold = D['fold']
Hy = z['last']; rows = []; ty = torch.tensor(y, device='cuda')
r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for L in RL:
    H = torch.tensor(Hy[:, L + 1].astype(np.float32), device='cuda'); pred = {}
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; mu = torch.tensor(D[f'mu|{f}|{L}'], device='cuda'); Hc = H - mu
        iso = IsotonicRegression(out_of_bounds='clip').fit((Hc[tr] @ torch.tensor(D[f'time|{f}|{L}'], device='cuda')).cpu().numpy(), y[tr])
        pred.setdefault(('time coordinate only', 'isotonic'), np.zeros(len(y)))[te] = iso.predict((Hc[te] @ torch.tensor(D[f'time|{f}|{L}'], device='cuda')).cpu().numpy())
        for nm, k in [('raw', None), ('time removed', 'time'), ('PC1 removed', 'pc1'), ('orthogonal PC removed', 'pc2orth'), ('period subspace removed', 'period')]:
            X = Hc
            if k: U = torch.tensor(np.atleast_2d(D[f'{k}|{f}|{L}']), device='cuda'); X = Hc - (Hc @ U.T) @ U
            s = X[tr].std(0) + 1e-6; Xs = X / s; m = Xs[tr].mean(0); Xs = Xs - m
            pr = P31.ridge_loo(Xs[tr], ty[tr][:, None], Xs[te]); pr = pr[0] if isinstance(pr, tuple) else pr
            pred.setdefault((nm, 'ridge'), np.zeros(len(y)))[te] = pr.squeeze().cpu().numpy()
            pred.setdefault((nm, 'mlp'), np.zeros(len(y)))[te] = P32.mlp_fit_predict(Xs[tr], ty[tr], Xs[te], g[tr]).cpu().numpy()
            pred.setdefault((nm, 'knn'), np.zeros(len(y)))[te] = P32.knn_predict(X[tr], ty[tr], X[te]).cpu().numpy()
    for (nm, m), p in pred.items():
        rows.append(dict(model=tag, layer=L, state=nm, probe=m, mae=float(np.abs(p - y).mean()), r2=float(r2(p)), r=float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else np.nan))
    print(pd.DataFrame(rows)[lambda d: d.layer == L].round(3).to_string(), flush=True)
pd.DataFrame(rows).to_csv(T / 'results/agg' / f'offline_probes__{tag}.csv', index=False)
