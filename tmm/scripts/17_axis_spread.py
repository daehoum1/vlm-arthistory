"""Spread of the paintings along the year axis u (three removal layers, last prompt token) under every question without intervention.
-> results/agg/axis_spread.csv (SD of the centered projection, and r with the year)"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); from tcommon import *
out = []; w = wikidata().set_index('file')
for m in ('Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'):
    for q in TASKS:
        r = S.raw(m, 'wd', q); r = r[(r.cond == 'none') & r.file.isin(w.index[w.common])]
        for L in MODELS[m][2]: z = np.array([d[str(L)][0] for d in r.d]); out.append(dict(model=m, question=q, layer=L, sd=z.std(), mean=z.mean(), r=np.corrcoef(z, w.year.loc[r.file])[0, 1]))
A = pd.DataFrame(out); A.to_csv(T / 'results/agg/axis_spread.csv', index=False); print(A.pivot_table(index=['model', 'question'], columns='layer', values='sd', sort=False).round(1).to_string()); print(A.pivot_table(index=['model', 'question'], columns='layer', values='r', sort=False).round(2).to_string())
