"""Style-time statistics (all dated images) and a style-balanced evaluation sample.

Outputs: data/style_time.csv, data/eval_sample.csv
Rules: year must lie inside the style's [P1, P99] range; <=250 per style; <=15 per artist within a style; seed 0.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PER_STYLE, PER_ARTIST, SEED = 250, 15, 0

df = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
d = df[df.year.notna()].copy(); d['year'] = d.year.astype(int)
q = d.groupby('style').year.quantile([.01, .25, .5, .75, .99]).unstack()
q.columns = ['p01', 'p25', 'median', 'p75', 'p99']
q['n_dated'] = d.groupby('style').size()
q.to_csv(ROOT / 'data' / 'style_time.csv')

d = d.join(q[['p01', 'p99']], on='style')
d['outlier'] = (d.year < d.p01) | (d.year > d.p99)
c = d[~d.outlier]
c = (c.sample(frac=1, random_state=SEED)
       .groupby(['style', 'artist_slug'], group_keys=False).head(PER_ARTIST)
       .groupby('style', group_keys=False).head(PER_STYLE))
c = c[['file', 'path', 'style', 'artist_slug', 'year', 'wd_year', 'pid']].sort_values('file').reset_index(drop=True)
c.to_csv(ROOT / 'data' / 'eval_sample.csv', index=False)
print(f'dated {len(d)}, outliers removed {int(d.outlier.sum())}, sample {len(c)}, artists {c.artist_slug.nunique()}')
print(c['style'].value_counts().to_string())
print('year range', c.year.min(), c.year.max(), '; by century:', (c.year // 100 * 100).value_counts().sort_index().to_dict())
