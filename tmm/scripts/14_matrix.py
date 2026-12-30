"""Cross-removal matrix (v5): axis of question s (first principal component, no labels) removed while question t is answered.
Performance: year = Pearson r; style = accuracy; threshold = AUC of the A/B log-odds (per prompt); copy = exact rate. Also balanced accuracy
for thresholds. Wikidata common sample, paired bootstrap. -> results/agg/matrix.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); FMT = import_module('12_format'); from tcommon import *
rows = []; PRE = sys.argv[1] if len(sys.argv) > 1 else 'xm'; SUF = {'xm': '|three|1', 'xw': '|w2|1'}[PRE]
for tag in ('Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'):
    d, W, g, nc = S.sample('wd', 'common'); y = d.year.values.astype(float)
    for t in TASKS:
        raw = S.raw(tag, 'wd', t)
        if raw is None or not raw.cond.str.startswith(PRE + '|').any(): continue
        def perf(c):
            p = S.pred(tag, 'wd', t, c, d.index)
            if p is None: return None
            if t == 'year': ok = ~np.isnan(p); return S.corr(p, y, W, ok), S.mean(np.where(ok, abs(p - y), np.nan), W)
            if t == 'style': e = S.mean((p == d['style'].values).astype(float), W); return e, S.mean((p != S.pred(tag, 'wd', t, 'none', d.index)).astype(float), W)
            if t == 'copy': e = S.mean((p == d.copy_n.values).astype(float), W); return e, e
            Th = int(t[2:]); pos = y < Th; r = raw[raw.cond == c].set_index('file').reindex(d.index); m = np.array([z[0] - z[1] for z in r.fl]) * (1 if t.startswith('ab') else -1); return FMT.auc(m, pos, W), FMT.ba(np.where(np.isnan(p), np.nan, p == pos), pos, W)
        for s in ['none'] + [f'{PRE}|{q}{SUF}' for q in TASKS]:
            e = perf(s)
            if e is None: continue
            r = dict(model=tag, target=t, source=s.split('|')[1] if s != 'none' else 'none'); S.put(r, 'perf', e[0]); S.put(r, 'second', e[1]); rows.append(r)
M = pd.DataFrame(rows); M.to_csv(T / 'results/agg' / ('matrix.csv' if PRE == 'xm' else 'matrix_window.csv'), index=False)
if len(M):
    for m, q in M.groupby('model'): print(m); print(q.pivot(index='source', columns='target', values='perf').reindex(index=['none'] + list(TASKS), columns=list(TASKS)).round(3).to_string()); print(q.pivot(index='source', columns='target', values='second').reindex(index=['none'] + list(TASKS), columns=list(TASKS)).round(3).to_string())
