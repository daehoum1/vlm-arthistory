"""Directions for the TMM experiments, from WikiArt states only.  usage: 03_directions.py <tag>
Keys 'name|f|L' with f in 0..4 (training folds that exclude the test artists) and 'ext' (for Wikidata).
time = covariance direction (Eq. 1); pc1; pc2orth; shuf0-2; randorth0-4; within; between; shufws; period (rank 6) with
control pcP; style (rank 26, style prompt) with control pcS; mu, nbar, sd|name. All vectors unit norm / orthonormal rows.
External set: time = renormalized mean of the fold directions (all sign-aligned by construction); everything else is
computed on all 5,580 states with that direction. Question-specific centers mu_<task> use states of the other prompts."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from sklearn.model_selection import GroupKFold; import torch
unit = lambda v: v / max(np.linalg.norm(v), 1e-12)
def orth(M):                     # orthonormal row basis of M (rows), dropping null directions
    U, s, Vt = np.linalg.svd(M, full_matrices=False); return Vt[s > 1e-6 * s[0]]
def pcs(H, k):                   # leading k principal directions (GPU eigh of the covariance, float32 then QR cleanup)
    X = torch.tensor(H, device='cuda', dtype=torch.float32); w, V = torch.linalg.eigh(X.T @ X / len(X)); V = V[:, -k:].flip(1).T
    return np.linalg.qr(V.cpu().numpy().astype(np.float64).T)[0].T * np.sign((np.linalg.qr(V.cpu().numpy().astype(np.float64).T)[0].T * V.cpu().numpy()).sum(1))[:, None], w.flip(0)[:k].cpu().numpy()
def build(H, y, sty, Hs, stys, u=None, seed=0, light=False):
    mu = H.mean(0); Hc = H - mu; yc = y - y.mean(); D = {}
    D['time'] = unit(yc @ Hc) if u is None else u; u = D['time']; P1, w = pcs(Hc, 10)
    D['pc1'] = P1[0] * np.sign(np.corrcoef(Hc @ P1[0], y)[0, 1])
    Hp = Hc - np.outer(Hc @ u, u); D['pc2orth'] = pcs(Hp, 1)[0][0]; D['pc2orth'] = unit(D['pc2orth'] - (D['pc2orth'] @ u) * u)
    if light: return {'mu': mu, 'nbar': np.linalg.norm(H, axis=1).mean(), **D, **({'mu_style': Hs.mean(0)} if Hs is not None else {})}
    for s in range(3): D[f'shuf{s}'] = unit(np.random.default_rng(seed * 100 + s).permutation(yc) @ Hc)
    Vg = P1[:10] - np.outer(P1[:10] @ u, u); r = np.random.default_rng(3000 + seed)
    for k in range(5): v = r.standard_normal(10) @ Vg; D[f'randorth{k}'] = unit(v - (v @ u) * u)
    for k in range(2): v = np.random.default_rng(5000 + 10 * seed + k).standard_normal(H.shape[1]); D[f'rand{k}'] = unit(v - (v @ u) * u)
    S = np.unique(sty); ms = {s: H[sty == s].mean(0) for s in S}; ym = {s: y[sty == s].mean() for s in S}
    D['within'] = unit((y - np.array([ym[s] for s in sty])) @ (H - np.stack([ms[s] for s in sty])))
    D['between'] = unit(sum((sty == s).sum() * (ym[s] - y.mean()) * (ms[s] - mu) for s in S))
    yq = y.copy(); g = np.random.default_rng(seed)
    for s in S: ix = np.where(sty == s)[0]; yq[ix] = y[g.permutation(ix)]
    D['shufws'] = unit((yq - y.mean()) @ Hc)
    c = np.clip(y // 100, 14, 20); D['period'] = orth(np.stack([(H[c == k].mean(0) - mu) * np.sqrt((c == k).mean()) for k in np.unique(c)]))
    Hq = Hc - Hc @ D['period'].T @ D['period']; D['pcP'] = pcs(Hq, len(D['period']))[0]
    out = {'mu': mu, 'nbar': np.linalg.norm(H, axis=1).mean()}
    if Hs is not None:
        m2 = Hs.mean(0); B = orth(np.stack([(Hs[stys == s].mean(0) - m2) * np.sqrt((stys == s).mean()) for s in np.unique(stys)])); D['style'] = B
        Hq = Hs - m2; Hq = Hq - Hq @ B.T @ B; D['pcS'] = pcs(Hq, len(B))[0]; out['mu_style'] = m2
        out['nbar_style'] = np.linalg.norm(Hs, axis=1).mean()
    for k, v in D.items(): out[k] = v; out['sd|' + k] = (Hc @ np.atleast_2d(v).T).std(0)
    return out
def main(tag, layers=None):
    hub, nl, RL, mid, _ = MODELS[tag]; layers = layers or list(range(RL[0], nl))
    ev = wikiart('eval_sample').set_index('file')
    z = np.load(P / 'results/hidden' / f'{tag}.npz', allow_pickle=True) if (P / 'results/hidden' / f'{tag}.npz').exists() else None
    if z is not None: files = z['files']; Hy = z['last']; off = 1
    else: q = np.load(T / 'results/states' / f'{tag}__year.npz', allow_pickle=True); files = q['files']; Hy = q['S']; off = 0
    ev = ev.loc[files]; y = ev.year.values.astype(float); sty = ev['style'].values
    f_s = T / 'results/states' / f'{tag}__style.npz'; Hst = None
    if f_s.exists(): q = np.load(f_s, allow_pickle=True); assert (q['files'] == files).all(); Hst = q['S']
    folds = list(GroupKFold(5).split(y, y, ev.artist_slug.values)); fold = np.zeros(len(y), int)
    for f, (_, te) in enumerate(folds): fold[te] = f
    extra = {t: np.load(T / 'results/states' / f'{tag}__{t}.npz', allow_pickle=True) for t in list(TASKS)[2:] if (T / 'results/states' / f'{tag}__{t}.npz').exists()}
    X_ = {t: q['S'] for t, q in extra.items()}; li = {t: {int(L): i for i, L in enumerate(q['layers'])} if 'layers' in q.files else {L: L for L in range(nl)} for t, q in extra.items()}; ef = {t: q['files'] for t, q in extra.items()}
    fmap = dict(zip(files, fold)); O = {'files': files, 'fold': fold}
    for L in layers:
        H = Hy[:, L + off].astype(np.float64); Hs = Hst[:, L].astype(np.float64) if Hst is not None else None
        R = {}
        for f, (tr, te) in enumerate(folds): R[f] = build(H[tr], y[tr], sty[tr], Hs[tr] if Hs is not None else None, sty[tr], seed=f, light=L not in RL)
        u = unit(np.mean([R[f]['time'] for f in range(5)], 0)); R['ext'] = build(H, y, sty, Hs, sty, u=u, seed=9, light=L not in RL)
        for f in R:
            for t, q in extra.items():
                keep = np.array([f == 'ext' or fmap[x] != f for x in ef[t]]); R[f][f'mu_{t}'] = X_[t][keep, li[t][L]].astype(np.float64).mean(0)
            for k, v in R[f].items(): O[f'{k}|{f}|{L}'] = np.asarray(v, dtype=np.float32)
        full = unit((y - y.mean()) @ (H - H.mean(0))); e = R['ext']
        print(tag, L, 'cos(ext,full)', round(float(u @ full), 5), 'cos(time,pc1) folds', [round(abs(float(R[f]['time'] @ R[f]['pc1'])), 3) for f in range(5)], 'ext', round(abs(float(u @ e['pc1'])), 3),
              *([] if 'within' not in e else ['shuf', [round(abs(float(u @ e[f'shuf{s}'])), 2) for s in range(3)], 'within', round(float(u @ e['within']), 2), 'period rank', len(e['period']), 'style rank', len(e['style']) if 'style' in e else None]), flush=True)
    (T / 'results/directions').mkdir(exist_ok=True); np.savez(T / 'results/directions' / f'{tag}.npz', **O)
if __name__ == '__main__': main(sys.argv[1], [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else None)
