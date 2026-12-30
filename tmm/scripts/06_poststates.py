"""Year decodability after an intervention, layer by layer (WikiArt 5,580; states of the last prompt token under the year
question). For each condition the states of all layers from the first removal layer on are collected with the fold-specific
directions, then ridge and kNN year probes are trained on the other artists' states of the SAME condition.
usage: 06_poststates.py <tag> [n_random]  ->  results/agg/poststates__<tag>.csv"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
from importlib import import_module
from concurrent.futures import ThreadPoolExecutor
P31, P32 = import_module('31_probe'), import_module('32_probe_nonlinear')
tag = sys.argv[1]; hub, nl, RL, mid, bs = MODELS[tag]; keep = list(range(RL[0], nl)); N = int(sys.argv[2]) if len(sys.argv) > 2 else 0
D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); fold = dict(zip(D['files'], D['fold']))
ev = wikiart('eval_sample'); ev = ev.sample(N, random_state=0).sort_index() if N else ev
E = Engine(hub); E.diag_u = {}; CO = ['none', 'time', 'pc1', 'matched']; S = {c: [] for c in CO}; t0 = time.time()
g = lambda k, L, F: torch.tensor(np.stack([D[f'{k}|{f}|{L}'] for f in F]), device='cuda', dtype=torch.float32)
QS = [q for q in TASKS]; Y = torch.tensor(ev.year.values.astype(np.float64), device='cuda'); ybar = Y.mean(); acc = {q: [0.0, 0.0] for q in QS}; at = 0     # sums for covariance directions, all layers
rows = [ev.iloc[i:i + bs] for i in range(0, len(ev), bs)]; prep = lambda b: E.prepare([WA_ROOT / p for p in b.path])
with ThreadPoolExecutor(3) as ex:
    q = [ex.submit(prep, b) for b in rows[:6]]; k = 6
    for i, b in enumerate(rows):
        base = E.prefill_image(*q.pop(0).result()); yb = (Y[at:at + len(b)] - ybar)[:, None, None]; at += len(b)
        for qq in QS[1:]:
            r = E.run(E.ask(base, [TASKS[qq].replace('{N}', str(n)) for n in b.copy_n]), decode=False, states=True); h = torch.stack([r['states'][L] for L in range(nl)], 1).double(); acc[qq][0] = acc[qq][0] + (yb * h).sum(0); acc[qq][1] = acc[qq][1] + h.sum(0)
        st = E.ask(base, [TASKS['year']] * len(b)); F = [int(fold[f]) for f in b.file]
        if k < len(rows): q.append(ex.submit(prep, rows[k])); k += 1
        for c in CO:
            op = None if c == 'none' else {L: [dict(mode='match', u=g('time', L, F), v=g('pc2orth', L, F), mu=g('mu', L, F), beta=1.0) if c == 'matched' else dict(mode='remove', U=g(c, L, F)[:, None], mu=g('mu', L, F), beta=1.0)] for L in RL}
            r = E.run(st, ops=op or {}, decode=False, states=True); S[c].append(torch.stack([r['states'][L] for L in keep], 1).half().cpu())
            if c == 'none': h = torch.stack([r['states'][L] for L in range(nl)], 1).double(); acc['year'][0] = acc['year'][0] + (yb * h).sum(0); acc['year'][1] = acc['year'][1] + h.sum(0)
        del st, base
        if i % 20 == 0: print(i, len(rows), round(time.time() - t0), 's', flush=True)
U = {k: (lambda c: c / c.norm(dim=1, keepdim=True))(v[0]) for k, v in acc.items()}        # sum (y - ybar) h = n cov(y, h), since sum (y - ybar) = 0
pd.DataFrame([dict(model=tag, layer=L, q1=a, q2=c, cos=float((U[a][L] @ U[c][L]).abs())) for a in QS for c in QS for L in range(nl)]).to_csv(T / 'results/agg' / f'axes_all__{tag}.csv', index=False)
del E.model; torch.cuda.empty_cache()
y = ev.year.values.astype(np.float32); ty = torch.tensor(y, device='cuda'); art = ev.artist_slug.values; PR = {'files': ev.file.values, 'year': y}; fo = np.array([fold[f] for f in ev.file]); out = []
for c in CO:
    X_ = torch.cat(S[c])
    for j, L in enumerate(keep):
        H = X_[:, j].float().cuda(); pr, pk, pm = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)); deep = L in (RL[-1], nl - 1)
        for f in range(5):
            tr, te = np.where(fo != f)[0], np.where(fo == f)[0]; mu, s = H[tr].mean(0), H[tr].std(0) + 1e-6
            p = P31.ridge_loo((H[tr] - mu) / s, ty[tr][:, None], (H[te] - mu) / s); pr[te] = (p[0] if isinstance(p, tuple) else p).squeeze().cpu().numpy()
            if deep: pm[te] = P32.mlp_fit_predict((H[tr] - mu) / s, ty[tr], (H[te] - mu) / s, art[tr]).cpu().numpy()
            pk[te] = P32.knn_predict(H[tr] - mu, ty[tr], H[te] - mu).cpu().numpy()
        r2 = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        if deep: PR.update({f'{c}|{L}|ridge': pr, f'{c}|{L}|knn': pk, f'{c}|{L}|mlp': pm}); np.savez(T / 'results/agg' / f'poststates_pred__{tag}.npz', **PR)
        out.append(dict(model=tag, cond=c, layer=L, ridge_mae=float(abs(pr - y).mean()), ridge_r2=r2(pr), knn_mae=float(abs(pk - y).mean()), knn_r2=r2(pk))); print(out[-1], flush=True)
        pd.DataFrame(out).to_csv(T / 'results/agg' / f'poststates__{tag}.csv', index=False)
