"""Robustness (no GPU): (a) year error by artist prominence, (b) Wikidata-consistent subset.
Prominence proxies (no annotation): artist's total WikiArt image count (tercile); painting has a Wikidata item.
Each MLLM is compared with the artist-disjoint SigLIP kNN baseline on the same stratum: if MLLMs recall famous
works, their advantage over the baseline should grow with prominence.
Output: results/robust_fame.csv, results/robust_wdsubset.csv
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
cnt = meta.artist_slug.value_counts()
ev['artist_n'] = ev.artist_slug.map(cnt)
ev['prom'] = pd.qcut(ev.artist_n, 3, labels=['low', 'mid', 'high'])
ev['in_wd'] = ev.pid.notna()
oof = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
ev['siglip'] = pd.Series(oof['kNN-20'], index=oof['files'])
rows, rows2 = [], []
for f in sorted(glob.glob(str(ROOT / 'results' / 'raw' / '*__year__full.jsonl'))):
    tag = Path(f).name.split('__')[0]
    p = pd.read_json(f, lines=True).set_index('file')['pred']
    e = ev.assign(pred=p.reindex(ev.index).values)
    e = e[e.pred.notna()]
    e['err'] = (e.pred - e.year).abs(); e['err_b'] = (e.siglip - e.year).abs()
    for col in ['prom', 'in_wd']:
        for k, g in e.groupby(col, observed=True):
            rows.append(dict(model=tag, split=col, stratum=str(k), n=len(g), mae=g.err.mean(), medae=g.err.median(),
                             baseline_mae=g.err_b.mean(), gap=g.err_b.mean() - g.err.mean(), exact=(g.err == 0).mean(),
                             exact_baseline=(g.err_b == 0).mean()))
    w = e[e.wd_year.notna()]
    agree = (w.wd_year - w.year).abs() <= 5
    rows2.append(dict(model=tag, n_all=len(e), mae_all=e.err.mean(), n_wd_consistent=int(agree.sum()),
                      mae_wd_consistent=w[agree].err.mean(), baseline_wd_consistent=w[agree].err_b.mean(),
                      mae_vs_wd_year=(w[agree].pred - w[agree].wd_year).abs().mean()))
pd.DataFrame(rows).round(3).to_csv(ROOT / 'results' / 'robust_fame.csv', index=False)
pd.DataFrame(rows2).round(3).to_csv(ROOT / 'results' / 'robust_wdsubset.csv', index=False)
print(pd.DataFrame(rows).round(3).pivot_table(index='model', columns=['split', 'stratum'], values='gap').to_string())
print(pd.DataFrame(rows).round(3).pivot_table(index='model', columns=['split', 'stratum'], values='exact').to_string())
print(pd.DataFrame(rows2).round(1).to_string())
