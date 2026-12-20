"""Revision 1 (R2.5): does the direct year answer add information beyond the model's style distribution?
Year predictors (all from WikiArt reference years of artists outside the test fold; 5 artist-disjoint folds):
  global median; predicted-style median; true-style median (oracle reference);
  mixture mean / mixture median of p_style(y|x) = sum_s p(s|x) q_h(y|s)   (p(s|x): softmax of teacher-forced option
  log-probs; q_h: Gaussian KDE, h = 15 y); direct generated year; SigLIP kNN year.
Also: combination of direct year and mixture median (does adding the direct year reduce error?).
Subsets: all, style correct/wrong, family correct/wrong (w.r.t. the option-score argmax), hard (tails).
Output: results/rev1/rq3_mixture__<tag>.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy')
ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(1150, 2051)

def kde_table(ref, keys, h):
    T = np.zeros((len(keys), len(GRID)))
    for j, k in enumerate(keys):
        ys = ref[k]
        d = np.exp(-0.5 * ((GRID[:, None] - ys[None, :]) / h) ** 2).sum(1) if len(ys) else np.ones(len(GRID))
        T[j] = d / d.sum()
    return T

def wmedian(P):
    c = np.cumsum(P, 1); return GRID[(c >= 0.5 * c[:, -1:]).argmax(1)]

def main(tag, h=15.0):
    z = np.load(ROOT / 'results' / 'scores' / f'{tag}.npz', allow_pickle=True)
    keys = z['keys']; lp = z['logp']; p = np.exp(lp - np.logaddexp.reduce(lp, 1, keepdims=True))
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    y = ev.year.values.astype(float); g = ev.artist_slug.values; true = ev['style'].values
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    pool = meta[meta.year.notna() & ~meta.file.isin(set(ev.index))]
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index).values.astype(float)
    sig = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
    sigy = pd.Series(sig['kNN-20'], index=sig['files']).reindex(ev.index).values
    P = {k: np.full(len(y), np.nan) for k in ['global median', 'pred-style median', 'true-style median (oracle)',
                                             'mixture mean', 'mixture median', 'direct year', 'SigLIP kNN',
                                             'avg(direct, mixture median)']}
    for tr, te in GroupKFold(5).split(y, y, g):
        rd = pool[~pool.artist_slug.isin(set(g[te]))]
        ref = {k: rd.year[rd['style'] == k].values.astype(float) for k in keys}
        medk = np.array([np.median(ref[k]) for k in keys])
        T = kde_table(ref, keys, h); M = p[te] @ T
        P['global median'][te] = np.median(rd.year)
        P['pred-style median'][te] = medk[p[te].argmax(1)]
        P['true-style median (oracle)'][te] = pd.Series(medk, index=keys).reindex(true[te]).values
        P['mixture mean'][te] = (M * GRID).sum(1) / M.sum(1)
        P['mixture median'][te] = wmedian(M)
    P['direct year'] = gen; P['SigLIP kNN'] = sigy
    P['avg(direct, mixture median)'] = np.where(np.isnan(gen), P['mixture median'], (gen + P['mixture median']) / 2)
    am = keys[p.argmax(1)]; fam = np.vectorize(H.fam)
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    q = (y - st.p01.reindex(true).values) / (st.p99 - st.p01).reindex(true).values
    subsets = {'all': np.ones(len(y), bool), 'style correct': am == true, 'style wrong': am != true,
               'family correct': fam(am) == fam(true), 'family wrong': fam(am) != fam(true),
               'early tail (lowest 15% within style range)': q < 0.15, 'late tail (top 15%)': q > 0.85}
    rows = []
    for sn, m in subsets.items():
        for k, v in P.items():
            ok = m & ~np.isnan(v)
            rows.append(dict(model=tag, subset=sn, predictor=k, n=int(ok.sum()), mae=np.abs(v[ok] - y[ok]).mean(),
                             medae=np.median(np.abs(v[ok] - y[ok]))))
    out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'rev1' / f'rq3_mixture__{tag}.csv', index=False)
    print(out.pivot_table(index='predictor', columns='subset', values='mae').round(1).to_string())
    print(out.groupby('subset').n.max().to_string())

if __name__ == '__main__':
    main(sys.argv[1])
