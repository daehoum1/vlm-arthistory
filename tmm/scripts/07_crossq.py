"""Is the time direction of the year question also the temporal axis of the states under the other questions? (WikiArt, 5 folds)
For each question q and layer: held-out R2 of a ridge year probe on the raw states, after removing u_year, and after removing
the covariance direction of q itself; |cos(u_year, u_q)|.  -> results/agg/crossq__<tag>.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
tag = sys.argv[1]; RL = MODELS[tag][2]; D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); fold = D['fold']
ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[D['files']]; y = torch.tensor(ev.year.values.astype(np.float32), device='cuda'); AL = torch.logspace(0, 6, 13, device='cuda')
def ridge(Xtr, ytr, Xte):                       # dual ridge, penalty by leave-one-out
    m, s, ym = Xtr.mean(0), Xtr.std(0) + 1e-6, ytr.mean(); A, B = (Xtr - m) / s, (Xte - m) / s; w, V = torch.linalg.eigh(A @ A.T); w = w.clamp(min=0); a = V.T @ (ytr - ym); best = None
    for al in AL:
        c = V @ (a / (w + al)); d = (V ** 2 / (w + al)).sum(1); e = ((c / d) ** 2).mean()          # LOO residual = alpha_i / (K + al I)^-1_ii
        if best is None or e < best[0]: best = (e, c)
    return B @ (A.T @ best[1]) + ym
r2 = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()); out = []
H0 = np.load(P / 'results/hidden' / f'{tag}.npz', allow_pickle=True)['last'] if (P / 'results/hidden' / f'{tag}.npz').exists() else None
for q in ['year', 'style', f'ab{T1}', f'ab{T2}', 'copy']:
    if q == 'year': get = lambda L: H0[:, L + 1]
    else: z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); S, li = z['S'], {int(L): i for i, L in enumerate(z['layers'])}; assert (z['files'] == D['files']).all(); get = lambda L: S[:, li[L]]
    for L in RL:
        H = torch.tensor(get(L).astype(np.float32), device='cuda'); P_ = {k: torch.zeros(len(y), device='cuda') for k in ('raw', 'minus year direction', 'minus own direction')}; cs = []
        for f in range(5):
            tr, te = torch.tensor(np.where(fold != f)[0], device='cuda'), torch.tensor(np.where(fold == f)[0], device='cuda'); X = H - H[tr].mean(0); u = torch.tensor(D[f'time|{f}|{L}'], device='cuda'); v = (y[tr] - y[tr].mean()) @ X[tr]; v = v / v.norm(); cs.append(float((u @ v).abs()))
            for k, w in (('raw', None), ('minus year direction', u), ('minus own direction', v)): Z = X if w is None else X - (X @ w)[:, None] * w; P_[k][te] = ridge(Z[tr], y[tr], Z[te])
        out.append(dict(model=tag, question=q, layer=L, cos=np.mean(cs), **{k: r2(p) for k, p in P_.items()})); print(out[-1], flush=True); pd.DataFrame(out).to_csv(T / 'results/agg' / f'crossq__{tag}.csv', index=False)
