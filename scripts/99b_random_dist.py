"""Revision 1 (R1.5): time direction vs the empirical distribution of control directions (D4, 140 images).
Statistic per direction: antisymmetric shift A = (mean shift at +0.3 - mean shift at -0.3)/2 (removes the common
'later' drift of any large perturbation), for the year answer and for the median year of the chosen style.
Output: results/rev1/random_dist__<tag>.csv and a summary printed (rank / z of the time direction).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)['median']

def main(tag):
    d = pd.read_json(ROOT / 'results' / 'intervene' / f'{tag}__D4.jsonl', lines=True).drop_duplicates(['spec', 'file'], keep='last')
    rows = []
    for task in ['year', 'style']:
        b = d[d.spec == f'none|{task}'].set_index('file').pred
        bv = pd.to_numeric(b, errors='coerce') if task == 'year' else b.map(st)
        sub = d[d.spec.str.endswith('|' + task) & d.spec.str.startswith('add|')].copy()
        sub['dir'] = sub.spec.str.split('|').str[1]; sub['a'] = sub.spec.str.split('|').str[3].astype(float)
        for (dr, a), g in sub.groupby(['dir', 'a']):
            g = g.set_index('file'); v = pd.to_numeric(g.pred, errors='coerce') if task == 'year' else g.pred.map(st)
            rows.append(dict(task=task, dir=dr, alpha=a, shift=float(np.nanmean(v.values - bv.reindex(g.index).values)),
                             parse_fail=float(g.pred.isna().mean())))
    r = pd.DataFrame(rows)
    A = r.pivot_table(index=['task', 'dir'], columns='alpha', values='shift')
    A['A'] = (A[0.3] - A[-0.3]) / 2; A['S'] = (A[0.3] + A[-0.3]) / 2
    A = A.reset_index(); A['family'] = A.dir.str.replace(r'\d+$', '', regex=True)
    A.to_csv(ROOT / 'results' / 'rev1' / f'random_dist__{tag}.csv', index=False)
    for task in ['year', 'style']:
        t = A[(A.task == task) & (A.dir == 'global')].A.iloc[0]
        for fam in ['rand', 'randorth', 'pc2orth']:
            x = A[(A.task == task) & (A.family == fam)].A.values
            print(tag, task, fam, f'n={len(x)} control A mean {x.mean():.1f} sd {x.std():.1f} min {x.min():.1f} max {x.max():.1f} | time A {t:.1f}',
                  f'rank: time exceeds {np.mean(np.abs(x) < abs(t)):.2f} of |A|; z={(t - x.mean()) / (x.std() + 1e-9):.1f}')
    return A

if __name__ == '__main__':
    main(sys.argv[1])
