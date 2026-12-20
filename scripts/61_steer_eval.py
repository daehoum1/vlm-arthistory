"""RQ5 analysis: dose-response of steering. For each model/task/layer/direction: mean predicted year
(year task) or mean median-year of the predicted style (style task) vs alpha; slope (years per unit alpha,
fitted on |alpha|<=0.3), parse-failure rate, and for the style task the share of answers that changed.
Output: results/steer_summary.csv
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)['median']
rows = []
for f in glob.glob(str(ROOT / 'results' / 'steer__*.csv')):
    tag = Path(f).stem.split('__')[1]
    d = pd.read_csv(f)
    base = d[d.alpha == 0].set_index(['task', 'layer', 'file']).pred
    for (task, L, dname, seed), g in d.groupby(['task', 'layer', 'direction', 'seed']):
        g = pd.concat([g, d[(d.task == task) & (d.layer == L) & (d.alpha == 0)]]) if dname == 'random' else g
        y = pd.to_numeric(g.pred, errors='coerce') if task == 'year' else g.pred.map(st)
        g = g.assign(y=y)
        for al, h in g.groupby('alpha'):
            b = base.loc[(task, L)].reindex(h.file).values
            rows.append(dict(model=tag, task=task, layer=L, direction=dname, seed=seed, alpha=al,
                             mean_year=h.y.mean(), fail=h.y.isna().mean(), changed=(h.pred.astype(str).values != b.astype(str)).mean()))
s = pd.DataFrame(rows)
sl = []
for k, g in s.groupby(['model', 'task', 'layer', 'direction', 'seed']):
    gg = g[g.alpha.abs() <= 0.3].dropna(subset=['mean_year'])
    sl.append(dict(zip(['model', 'task', 'layer', 'direction', 'seed'], k), slope_per_0p1=np.polyfit(gg.alpha, gg.mean_year, 1)[0] / 10,
                   range_years=g.mean_year.max() - g.mean_year.min(), max_fail=g.fail.max()))
s.round(3).to_csv(ROOT / 'results' / 'steer_summary.csv', index=False)
pd.DataFrame(sl).round(2).to_csv(ROOT / 'results' / 'steer_slopes.csv', index=False)
print(pd.DataFrame(sl).round(1).to_string())
