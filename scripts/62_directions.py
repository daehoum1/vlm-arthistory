"""Fold-wise steering/removal directions from TRAINING artists only (revision 1).

Folds: GroupKFold(5) over the 5,580 eval images grouped by artist (identical to 31_probe.py), fold id per image saved.
For each fold f and layer L (decoder-layer output = hidden index L+1, last prompt token, year prompt) we estimate on
images NOT in fold f:
  global      c = mean_i (y_i - ybar)(h_i - hbar),                 u = c/||c||
  style_ctrl  c = mean_i (y_i - ybar_s(i))(h_i - hbar_s(i))         (within-style; true style used OFFLINE only)
  between     c = sum_s w_s (ybar_s - ybar)(hbar_s - hbar)          (between-style component)
  style_rel   top singular vector of the centred style-mean matrix after projecting out `global`
  shuf        global with years permuted (seed 0)
  shuf_ws     global with years permuted within style (seed 0)
  rand_k      Gaussian random unit vectors (seeds 0..19)
  randvm_k    variance-matched random unit vectors (natural projection SD equal to that of `global`), seeds 0..19
              -> turned out to be nearly parallel to `global` (see note); kept for the record only
  randorth_k  random unit vectors in the top-10-PC span, orthogonal to `global` (seeds 3000+fold)
  pc2orth     leading principal direction orthogonal to `global`
Also saved: training mean mu_L, mean norm nbar_L, natural projection SD of each direction, held-out correlation of the
projection with the year, cosine similarities.
Output: results/directions/<tag>.npz + <tag>_diag.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
unit = lambda v: v / max(np.linalg.norm(v), 1e-12)

def main(tag, layers):
    z = np.load(ROOT / 'results' / 'hidden' / f'{tag}.npz', allow_pickle=True)
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    y = ev.year.values.astype(np.float64); sty = ev['style'].values; grp = ev.artist_slug.values
    fold = np.zeros(len(y), int)
    folds = list(GroupKFold(5).split(y, y, grp))
    for f, (tr, te) in enumerate(folds):
        fold[te] = f
    out = {'fold': fold, 'files': z['files'], 'layers': np.array(layers)}
    diag = []
    for L in layers:
        H = z['last'][:, L + 1].astype(np.float64)
        for f, (tr, te) in enumerate(folds):
            Ht, yt, st = H[tr], y[tr], sty[tr]
            mu = Ht.mean(0); Hc = Ht - mu
            D = {}
            D['global'] = unit(((yt - yt.mean())[:, None] * Hc).mean(0))
            ms = {s: Ht[st == s].mean(0) for s in np.unique(st)}; ys = {s: yt[st == s].mean() for s in ms}
            Hw = Ht - np.stack([ms[s] for s in st]); yw = yt - np.array([ys[s] for s in st])
            D['style_ctrl'] = unit((yw[:, None] * Hw).mean(0))
            w = {s: (st == s).mean() for s in ms}
            D['between'] = unit(sum(w[s] * (ys[s] - yt.mean()) * (ms[s] - mu) for s in ms))
            M = np.stack([ms[s] - mu for s in ms]); M = M - np.outer(M @ D['global'], D['global'])
            D['style_rel'] = unit(np.linalg.svd(M, full_matrices=False)[2][0])
            rng = np.random.default_rng(0)
            yp = rng.permutation(yt); D['shuf'] = unit(((yp - yp.mean())[:, None] * Hc).mean(0))
            yq = yt.copy()
            for s in ms:
                idx = np.where(st == s)[0]; yq[idx] = yt[rng.permutation(idx)]
            D['shuf_ws'] = unit(((yq - yq.mean())[:, None] * Hc).mean(0))
            for k in range(20):
                D[f'rand{k}'] = unit(np.random.default_rng(1000 + k).standard_normal(H.shape[1]))
            sd_g = (Hc @ D['global']).std()
            # variance-matched random directions: v = cos(t) r_hi + sin(t) r_lo with r_hi (r_lo) a random unit vector in
            # the span of training principal components whose variance is above (below) the target variance; PCs are
            # uncorrelated, so var(v) = cos^2 var(r_hi) + sin^2 var(r_lo) and t is solved to match sd_g exactly.
            U, S, Vt = np.linalg.svd(Hc, full_matrices=False); pcv = S ** 2 / len(Hc)
            # hi = top-m PCs with mean variance >= target (m >= 1); lo = the next 400 PCs
            m = max([j for j in range(1, 201) if pcv[:j].mean() >= 1.0 * sd_g ** 2] or [1])
            hi, lo = np.arange(m), np.arange(m, m + 400)
            r2 = np.random.default_rng(2000 + f)
            for k in range(20):
                rh = unit(r2.standard_normal(len(hi)) @ Vt[hi]); rl = unit(r2.standard_normal(len(lo)) @ Vt[lo])
                vh, vl = (Hc @ rh).var(), (Hc @ rl).var()
                c2 = np.clip((sd_g ** 2 - vl) / (vh - vl), 0, 1)
                D[f'randvm{k}'] = unit(np.sqrt(c2) * rh + np.sqrt(1 - c2) * rl)
            k, tries = 20, m
            # NOTE (revision log): because `global` is nearly the first principal component at mid/late layers, the
            # variance-matched vectors above are close to +-global (|cos| ~ .9). Valid high-variance controls must be
            # orthogonal to `global`: randorth_k = random unit vectors in the span of the top-10 PCs with the `global`
            # component projected out; pc2orth = leading PC of the states after projecting out `global`.
            g0 = D['global']; Vg = Vt[:10] - np.outer(Vt[:10] @ g0, g0)
            r3 = np.random.default_rng(3000 + f)
            for k2 in range(20):
                v = r3.standard_normal(10) @ Vg; v = v - (v @ g0) * g0; D[f'randorth{k2}'] = unit(v)
            Hp = Hc - np.outer(Hc @ g0, g0)
            D['pc2orth'] = unit(np.linalg.svd(Hp[:, :], full_matrices=False)[2][0])
            for name, v in D.items():
                out[f'{name}|{f}|{L}'] = v.astype(np.float32)
                pj = (H[te] - mu) @ v
                diag.append(dict(layer=L, fold=f, direction=name, sd_train=(Hc @ v).std(), cos_pc1=float(abs(v @ Vt[0])), m_hi=m,
                                 heldout_corr_year=np.corrcoef(pj, y[te])[0, 1],
                                 cos_global=float(v @ D['global'])))
            out[f'mu|{f}|{L}'] = mu.astype(np.float32)
            out[f'nbar|{f}|{L}'] = np.array(np.linalg.norm(Ht, axis=1).mean(), dtype=np.float32)
            print(tag, L, f, 'm (hi PCs)', tries, flush=True)
    (ROOT / 'results' / 'directions').mkdir(exist_ok=True)
    np.savez(ROOT / 'results' / 'directions' / f'{tag}.tmp.npz', **out); (ROOT / 'results' / 'directions' / f'{tag}.tmp.npz').rename(ROOT / 'results' / 'directions' / f'{tag}.npz')
    d = pd.DataFrame(diag); d.to_csv(ROOT / 'results' / 'directions' / f'{tag}_diag.csv', index=False)
    d['dgroup'] = d.direction.str.replace(r'\d+$', '', regex=True)
    print(d.groupby(['layer', 'dgroup'])[['sd_train', 'heldout_corr_year', 'cos_global']].mean().round(3).to_string())

if __name__ == '__main__':
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(',')])
