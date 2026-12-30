"""Window removal (second to before third layer) against each of the five cumulatively matched controls, paired, both outcomes.
-> results/agg/window_contrasts.csv (rows: each control, and the mean of the five)"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); from tcommon import *
MI = ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1'); out = []
for sub in ('common', 'strict'):
    d, W, _, _ = S.sample('wd', sub); y = d.year.values.astype(float); s = d['style'].values
    for m in S.TAGS:
        if S.pred(m, 'wd', 'year', 'rm|time|w2|1', d.index) is None: continue
        for task in ('year', 'style'):
            f = (lambda c: S.mean(abs(S.pred(m, 'wd', 'year', c, d.index) - y), W)) if task == 'year' else (lambda c: 100 * S.mean((S.pred(m, 'wd', 'style', c, d.index) == s).astype(float), W))
            t = f('rm|time|w2|1'); C = [f(f'mi|{k}|w2|1') for k in MI]; avg = C[0]
            for c in C[1:]: avg = avg + c
            for n, c in list(zip(MI, C)) + [('mean', .2 * avg)]: e = t - c; out.append(dict(sample=sub, model=m, task=task, control=n, est=e.x, lo=e.ci[0], hi=e.ci[1], p=e.p))
o = pd.DataFrame(out); o.to_csv(T / 'results/agg/window_contrasts.csv', index=False); print(o[o['sample'] == 'common'].round(3).to_string(index=False))
