"""Does a year probe trained on the states of the YEAR question read the year from the states of the other questions?
Ridge probe per layer, artist-disjoint folds; states of the target question are centered with their own training mean.
Reported: held-out Pearson r of the prediction with the year, for the transferred probe and for a probe of the question itself.
-> results/agg/transfer__<tag>.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
tag = sys.argv[1]; nl, RL = MODELS[tag][1], MODELS[tag][2]; D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); fold = D['fold']; AL = torch.logspace(0, 6, 13, device='cuda')
ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[D['files']]; y = torch.tensor(ev.year.values.astype(np.float32), device='cuda'); fy = P / 'results/hidden' / f'{tag}.npz'
def load(q):
    if q == 'year' and fy.exists(): return np.load(fy, allow_pickle=True)['last'][:, 1:], {L: L for L in range(nl)}
    z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); return z['S'], {int(L): i for i, L in enumerate(z['layers'])}
def fit(A, t):
    w, V = torch.linalg.eigh(A @ A.T); w = w.clamp(min=0); a = V.T @ t; best = None
    for al in AL:
        c = V @ (a / (w + al)); e = ((c / (V ** 2 / (w + al)).sum(1)) ** 2).mean()
        if best is None or e < best[0]: best = (e, c)
    return A.T @ best[1]
S = {q: load(q) for q in ('year', 'style', f'ab{T1}', f'ab{T2}', 'copy')}; r = lambda p: float(torch.corrcoef(torch.stack([p, y]))[0, 1]); out = []
for L in sorted(set(np.linspace(0, nl - 1, 10).round().astype(int)) | set(RL)):
    H = {q: torch.tensor(s[:, li[L]].astype(np.float32), device='cuda') for q, (s, li) in S.items() if L in li}; pr = {(q, k): torch.zeros_like(y) for q in H for k in ('transfer', 'own')}
    for f in range(5):
        tr, te = torch.tensor(np.where(fold != f)[0], device='cuda'), torch.tensor(np.where(fold == f)[0], device='cuda'); t = y[tr] - y[tr].mean(); X = H['year']; sd = X[tr].std(0) + 1e-6; w = fit((X[tr] - X[tr].mean(0)) / sd, t)
        for q, Z in H.items():
            pr[q, 'transfer'][te] = ((Z[te] - Z[tr].mean(0)) / sd) @ w
            if L in RL: s2 = Z[tr].std(0) + 1e-6; pr[q, 'own'][te] = ((Z[te] - Z[tr].mean(0)) / s2) @ fit((Z[tr] - Z[tr].mean(0)) / s2, t)
    for q in H: out.append(dict(model=tag, layer=int(L), question=q, r_transfer=r(pr[q, 'transfer']), r_own=r(pr[q, 'own']) if L in RL else np.nan))
    print(L, {o['question']: (round(o['r_transfer'], 2), round(o['r_own'], 2)) for o in out if o['layer'] == L}, flush=True); pd.DataFrame(out).to_csv(T / 'results/agg' / f'transfer__{tag}.csv', index=False)
