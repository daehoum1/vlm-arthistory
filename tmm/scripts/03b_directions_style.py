"""(v3, exploratory) Directions estimated from the states of the STYLE question on WikiArt: timeS (covariance with the year),
pc1S, pc2orthS, periodS (rank 6) with control pcPS, muS.  -> results/directions/<tag>__S.npz (same key scheme as 03)."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from importlib import import_module
M = import_module('03_directions'); tag = sys.argv[1]; nl, RL = MODELS[tag][1], MODELS[tag][2]
z = np.load(T / 'results/states' / f'{tag}__style.npz', allow_pickle=True); D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True); assert (z['files'] == D['files']).all()
ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[z['files']]; y = ev.year.values.astype(float); fold = D['fold']; O = {}
def b(H, y, u=None):
    mu = H.mean(0); Hc = H - mu; yc = y - y.mean(); u = M.unit(yc @ Hc) if u is None else u; p1 = M.pcs(Hc, 1)[0][0]; Hp = Hc - np.outer(Hc @ u, u); p2 = M.pcs(Hp, 1)[0][0]
    c = np.clip(y // 100, 14, 20); B = M.orth(np.stack([(H[c == k].mean(0) - mu) * np.sqrt((c == k).mean()) for k in np.unique(c)])); Hq = Hc - Hc @ B.T @ B
    return dict(muS=mu, timeS=u, pc1S=p1, pc2orthS=M.unit(p2 - (p2 @ u) * u), periodS=B, pcPS=M.pcs(Hq, len(B))[0])
for L in RL:
    H = z['S'][:, L].astype(np.float64); R = {f: b(H[fold != f], y[fold != f]) for f in range(5)}; R['ext'] = b(H, y, M.unit(np.mean([R[f]['timeS'] for f in range(5)], 0)))
    for f in R:
        for k, v in R[f].items(): O[f'{k}|{f}|{L}'] = np.asarray(v, dtype=np.float32)
    print(tag, L, '|cos(timeS, time)|', round(abs(float(R['ext']['timeS'] @ D[f'time|ext|{L}'])), 3), '|cos(timeS, pc1S)|', round(abs(float(R['ext']['timeS'] @ R['ext']['pc1S'])), 3), flush=True)
np.savez(T / 'results/directions' / f'{tag}__S.npz', **O)
