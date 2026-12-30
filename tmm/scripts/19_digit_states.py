"""(v9, exploratory) Is the year still readable at the tokens that write it?  Last-layer states at the last prompt token (writes the
first digit) and at the first and second generated token (write the second and third digit) under four conditions, WikiArt with
fold-specific directions; ridge and kNN year probes trained on other artists' states of the same condition and position. Sample: the
1,071 intervention paintings (evaluated) plus 2,000 further evaluation paintings (training only, seed 0).
usage: 19_digit_states.py <tag>  -> results/agg/digit_probes__<tag>.csv"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
from importlib import import_module
from concurrent.futures import ThreadPoolExecutor
P32 = import_module('32_probe_nonlinear'); tag = sys.argv[1]; hub, nl, RL, mid, bs = MODELS[tag]; D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); fold = dict(zip(D['files'], D['fold']))
ev = wikiart('eval_sample'); rm = set(wikiart('rev_remove').file); a = ev[ev.file.isin(rm)]; b_ = ev[~ev.file.isin(rm)].sample(2000, random_state=0); df = pd.concat([a, b_]).sort_index(); E = Engine(hub); E.diag_u = {}; E.max_new = 4
CO = {'none': None, 'time, three layers': ('rm', RL), 'time, window': ('rm', range(RL[1], RL[2])), 'matched control, window': ('mi', range(RL[1], RL[2]))}
def ops(c, F):
    if CO[c] is None: return None
    k, Ls = CO[c]; g = lambda n, L: torch.tensor(np.stack([D[f'{n}|{f}|{L}'] for f in F]), device='cuda', dtype=torch.float32); o = {}
    for L in Ls:
        u, mu = g('time', L), g('mu', L)
        if k == 'rm': o[L] = [dict(mode='remove', U=u[:, None], mu=mu, beta=1.0)]
        else: v = g('pc2orth', RL[1]); v = v - (v * u).sum(-1, keepdim=True) * u; o[L] = [dict(mode='inc', u=u, v=v / v.norm(dim=-1, keepdim=True), mu=mu)]
    return o
rows = [df.iloc[i:i + bs] for i in range(0, len(df), bs)]; S = []; ans = []; t0 = time.time()
with ThreadPoolExecutor(3) as ex:
    q = [ex.submit(lambda b: E.prepare([WA_ROOT / p for p in b.path]), b) for b in rows[:5]]; k = 5
    for i, b in enumerate(rows):
        st = E.ask(E.prefill_image(*q.pop(0).result()), [TASKS['year']] * len(b)); F = [int(fold[f]) for f in b.file]
        if k < len(rows): q.append(ex.submit(lambda b: E.prepare([WA_ROOT / p for p in b.path]), rows[k])); k += 1
        ts = E.tile(st, len(CO)); E.mcap = {nl - 1: []}; R = E.run_multi(ts, E.merge([ops(c, F) for c in CO])); s = torch.stack(E.mcap[nl - 1][:3]); E.mcap = None        # [3 steps, C*B, d]
        S.append(s.view(3, len(CO), len(b), -1).half().cpu()); ans.append([[parse('year', t)[0] for t in r['text']] for r in R]); del ts, st
        if i % 20 == 0: print(i, len(rows), round(time.time() - t0), 's', flush=True)
S = torch.cat(S, 2); ans = np.concatenate([np.array(a, dtype=float) for a in ans], 1); del E.model; torch.cuda.empty_cache()
y = df.year.values.astype(np.float32); ty = torch.tensor(y, device='cuda'); fo = np.array([fold[f] for f in df.file]); te_ = df.file.isin(rm).values; AL = torch.logspace(0, 6, 13, device='cuda'); out = []
def ridge(A, t, B):
    m, s, tm = A.mean(0), A.std(0) + 1e-6, t.mean(); A, B = (A - m) / s, (B - m) / s; w, V = torch.linalg.eigh(A @ A.T); w = w.clamp(min=0); z = V.T @ (t - tm); best = None
    for al in AL:
        c = V @ (z / (w + al)); e = ((c / (V ** 2 / (w + al)).sum(1)) ** 2).mean()
        if best is None or e < best[0]: best = (e, c)
    return B @ (A.T @ best[1]) + tm
for j, c in enumerate(CO):
    for p in range(3):
        X = S[p, j].float().cuda(); pr, pk = np.zeros(len(y)), np.zeros(len(y))
        for f in range(5):
            tr, te = torch.tensor(np.where(fo != f)[0], device='cuda'), torch.tensor(np.where(fo == f)[0], device='cuda'); pr[te.cpu()] = ridge(X[tr], ty[tr], X[te]).cpu().numpy(); mu = X[tr].mean(0); pk[te.cpu()] = P32.knn_predict(X[tr] - mu, ty[tr], X[te] - mu).cpu().numpy()
        g = lambda v: float(np.nanmean(abs(v - y)[te_])); out.append(dict(model=tag, cond=c, position=['last prompt token', 'first digit token', 'second digit token'][p], ridge_mae=g(pr), knn_mae=g(pk), ridge_r=float(np.corrcoef(pr[te_], y[te_])[0, 1]), answer_mae=g(ans[j]), answer_r=float(np.ma.corrcoef(np.ma.masked_invalid(ans[j][te_]), y[te_])[0, 1]))); print(out[-1], flush=True)
pd.DataFrame(out).to_csv(T / 'results/agg' / f'digit_probes__{tag}.csv', index=False)
