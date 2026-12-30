"""Paired contrasts of style accuracy between subspace removals and controls of equal rank. -> results/agg/style_contrasts.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); from tcommon import *
out = []
for ds, sub in (('wd', 'common'), ('wd', 'strict'), ('wa', 'wa')):
    d, W, _, _ = S.sample(ds, sub); s = d['style'].values
    for m in ('Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'):
        for n, a, b in (('OwnPeriod', 'rmc|periodS|three|1', 'rmc|pcPS|three|1'), ('OwnAxis', 'rmc|timeS|three|1', 'mtc|pc2orthS|three|1'), ('Period', 'rm|period|three|1', 'rm|pcP|three|1'), ('Style', 'rm|style|three|1', 'rm|pcS|three|1')):
            p, q = S.pred(m, ds, 'style', a, d.index), S.pred(m, ds, 'style', b, d.index)
            if p is None or q is None: continue
            e = 100 * (S.mean((p == s).astype(float), W) - S.mean((q == s).astype(float), W)); out.append(dict(ds=ds, sample=sub, model=m, name=n, contrast=f'{a} - {b}', est=e.x, lo=e.ci[0], hi=e.ci[1], p=e.p))
pd.DataFrame(out).to_csv(T / 'results/agg/style_contrasts.csv', index=False); print(pd.DataFrame(out).drop(columns='contrast').round(3).to_string())
