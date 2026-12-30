"""Per question and layer: covariance direction of the year u_q, its |cos| with the first principal component of the states and
with u of the year question, share of variance along u_q, and held-out |r| (5 folds) of the year with the projection.
-> results/agg/axes__<tag>.csv and axes_matrix__<tag>.csv (|cos| between questions at the removal layers)"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
tag = sys.argv[1]; nl, RL = MODELS[tag][1], MODELS[tag][2]; D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); fold = torch.tensor(D['fold'], device='cuda')
ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[D['files']]; y = torch.tensor(ev.year.values.astype(np.float32), device='cuda'); yc = y - y.mean(); fy = P / 'results/hidden' / f'{tag}.npz'
def load(q):
    if q == 'year' and fy.exists(): return np.load(fy, allow_pickle=True)['last'][:, 1:], {L: L for L in range(nl)}
    z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); assert (z['files'] == D['files']).all(); return z['S'], {int(L): i for i, L in enumerate(z['layers'])}
U, out = {}, []; un = lambda v: v / v.norm()
for q in [k for k in ('year', 'style', f'ab{T1}', f'ba{T1}', f'ab{T2}', f'ba{T2}', 'copy') if k == 'year' or (T / 'results/states' / f'{tag}__{k}.npz').exists()]:
    S, li = load(q)
    for L in sorted(li):
        H = torch.tensor(S[:, li[L]].astype(np.float32), device='cuda'); X = H - H.mean(0); u = un(yc @ X); U[q, L] = u
        v = torch.randn(X.shape[1], device='cuda')
        for _ in range(60): v = un(X.T @ (X @ v))                                  # power iteration for PC1
        pr = torch.zeros_like(y)
        for f in range(5): tr, te = fold != f, fold == f; Z = H - H[tr].mean(0); w = un((y[tr] - y[tr].mean()) @ Z[tr]); pr[te] = Z[te] @ w
        out.append(dict(model=tag, question=q, layer=L, cos_pc1=float((u @ v).abs()), cos_year=float((u @ U['year', L]).abs()), var_share=float((X @ u).var() / X.var(0).sum()), heldout_r=float(torch.corrcoef(torch.stack([pr, y]))[0, 1])))
A = pd.DataFrame(out); A.to_csv(T / 'results/agg' / f'axes__{tag}.csv', index=False); qs = list(dict.fromkeys(A.question))
pd.DataFrame([dict(model=tag, layer=L, q1=a, q2=b, cos=float((U[a, L] @ U[b, L]).abs())) for L in RL for a in qs for b in qs if (a, L) in U and (b, L) in U]).to_csv(T / 'results/agg' / f'axes_matrix__{tag}.csv', index=False)
print(A[A.layer.isin(RL)].round(3).to_string()); print(A[A.question == 'style'].iloc[::3].round(2).to_string())
