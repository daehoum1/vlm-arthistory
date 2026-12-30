"""run_multi (several conditions per batch) vs run (one condition at a time): same answers, same projections."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch, engine
tag = sys.argv[1]; hub, nl, RL, mid, bs = MODELS[tag]; E = Engine(hub); bs = min(bs, 16); w = wikidata(); b = w[w.common].iloc[100:100 + bs]; D = np.load(T / 'results/directions' / f'{tag}.npz')
v = lambda k, L: torch.tensor(D[f'{k}|ext|{L}'][None], device='cuda'); E.diag_u = {L: dict(u=v('time', L), mu=v('mu', L)) for L in RL}
rm = lambda k, Ls: {L: [dict(mode='remove', U=v(k, L)[:, None] if v(k, L).ndim == 2 else v(k, L), mu=v('mu', L), beta=1.0)] for L in Ls}
C = [None, rm('time', RL), rm('pc1', [mid]), rm('period', RL), {L: [dict(mode='match', u=v('time', L), v=v('pc2orth', L), mu=v('mu', L), beta=1.0)] for L in range(RL[0], nl)}, {mid: [dict(mode='add', v=.3 * float(D[f'nbar|ext|{mid}']) * v('time', mid))]}, None, rm('time', range(RL[0], nl))]
base = E.prefill_image(*E.prepare([WD_ROOT / p for p in b.path])); bad = tot = 0; t1 = t2 = 0
for task in sys.argv[2:] or ['year']:
    st = E.ask(base, [TASKS[task]] * len(b)); torch.cuda.synchronize(); t = time.time(); engine.ALL_ATTENTION_FUNCTIONS['sdpa'] = engine._sdpa; A = [E.run(st, ops=o, record=True) for o in C]; engine.ALL_ATTENTION_FUNCTIONS['sdpa'] = engine._sdpa_single; torch.cuda.synchronize(); t1 += time.time() - t; t = time.time(); ts = E.tile(st, len(C)); M = E.run_multi(ts, E.merge(C)); del ts; torch.cuda.synchronize(); t2 += time.time() - t
    for i, (x, y) in enumerate(zip(A, M)):
        n = sum(p != q for p, q in zip(x['text'], y['text'])); bad += n; tot += len(b); L = RL[-1]; print(task, i, 'text diff', n, '/', len(b), 'steps', x['diag'][L].shape[1], y['diag'][L].shape[1], '|dz| first token', float(abs(x['diag'][L][:, 0, :2] - y['diag'][L][:, 0, :2]).max().round(3)), 'scale', float(abs(x['diag'][L][:, 0, 0]).mean().round(1)))
print('different answers', bad, 'of', tot, 'sequential', round(t1, 1), 's  batched', round(t2, 1), 's  mem', round(torch.cuda.max_memory_allocated() / 1e9))
