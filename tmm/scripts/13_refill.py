"""(v4c, exploratory) Is the fixed time axis refilled after removal?  For each layer from the first site on: correlation of the
projection on the intact axis u_L (last prompt token, year question) with the true year, and its SD relative to no intervention.
Wikidata common sample. usage: 13_refill.py <tag>  -> results/agg/refill__<tag>.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
from concurrent.futures import ThreadPoolExecutor
tag = sys.argv[1]; hub, nl, RL, mid, bs = MODELS[tag]; D = np.load(T / 'results/directions' / f'{tag}.npz'); v = lambda k, L: torch.tensor(D[f'{k}|ext|{L}'][None], device='cuda'); dense = list(range(RL[0], nl))
E = Engine(hub); E.diag_u = {L: dict(u=v('time', L), mu=v('mu', L)) for L in dense}; w = wikidata(); w = w[w.common]; rows = [w.iloc[i:i + bs] for i in range(0, len(w), bs)]
rm = lambda Ls: {L: [dict(mode='remove', U=v('time', L)[:, None], mu=v('mu', L), beta=1.0)] for L in Ls}
C = {'none': None, 'first site': rm(RL[:1]), 'three sites': rm(RL), 'third site': rm(RL[2:])}; M = E.merge(list(C.values())); Z = {c: [] for c in C}; E.max_new = 1
with ThreadPoolExecutor(3) as ex:
    for b, inp in zip(rows, ex.map(lambda b: E.prepare([WD_ROOT / p for p in b.path]), rows)):
        st = E.ask(E.prefill_image(*inp), [TASKS['year']] * len(b)); ts = E.tile(st, len(C))
        for c, r in zip(C, E.run_multi(ts, M)): Z[c].append(np.stack([r['diag'][L][:, 0, :2] for L in dense], 1))
        del ts, st
y = w.year.values.astype(float); out = []; Z = {c: np.concatenate(z) for c, z in Z.items()}; np.savez(T / 'results/agg' / f'refill__{tag}.npz', files=w.file.values, layers=dense, **{c.replace(' ', '_'): z for c, z in Z.items()})
for c, z in Z.items():
    for j, L in enumerate(dense):
        for k, n in ((0, 'before'), (1, 'after')): x = z[:, j, k]; out.append(dict(model=tag, cond=c, layer=L, point=n, r=float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-6 else np.nan, sd_ratio=float(x.std() / Z['none'][:, j, 0].std())))
A = pd.DataFrame(out); A.to_csv(T / 'results/agg' / f'refill__{tag}.csv', index=False); print(A[A.point == 'after'].pivot(index='layer', columns='cond', values=['r', 'sd_ratio']).round(2).to_string())
