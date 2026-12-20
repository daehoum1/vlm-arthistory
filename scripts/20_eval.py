"""Score raw generations: style accuracy, year error, temporal error distance, style-year consistency.

Usage: python scripts/20_eval.py <model_tag> <sample_tag>
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load(mtag, task, stag):
    p = ROOT / 'results' / 'raw' / f'{mtag}__{task}__{stag}.jsonl'
    return pd.DataFrame([json.loads(l) for l in p.open()]) if p.exists() else None

def main(mtag, stag):
    gt = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    rng = np.random.default_rng(0)
    rep = {}

    s = load(mtag, 'style', stag)
    if s is not None:
        s = s.merge(gt, on='file')
        s['correct'] = s.pred == s['style']
        per = s.groupby('style').correct.mean()
        rep['style_n'] = len(s)
        rep['style_parse_fail'] = float((s.parse == 'fail').mean())
        rep['style_acc'] = float(s.correct.mean())
        rep['style_bacc'] = float(per.mean())
        # temporal distance of errors: |median(pred style) - true year|, vs. a random wrong style
        w = s[~s.correct & s.pred.notna()]
        d_err = (w.pred.map(st['median']) - w.year).abs()
        others = [[k for k in st.index if k != t] for t in w['style']]
        rnd = [st.loc[rng.choice(o), 'median'] for o in others]
        d_rnd = (pd.Series(rnd, index=w.index) - w.year).abs()
        rep['err_time_dist_median'] = float(d_err.median())
        rep['rand_wrong_time_dist_median'] = float(d_rnd.median())
        rep['top_confusions'] = (w.groupby(['style', 'pred']).size().sort_values(ascending=False)
                                 .head(10).rename('n').reset_index().values.tolist())

    y = load(mtag, 'year', stag)
    if y is not None:
        y = y.merge(gt, on='file')
        ok = y.pred.notna()
        e = (y.pred[ok] - y.year[ok]).abs()
        rep['year_n'] = len(y)
        rep['year_parse_fail'] = float((~ok).mean())
        rep['year_mae'] = float(e.mean())
        rep['year_medae'] = float(e.median())
        rep['year_within10'] = float((e <= 10).mean())
        rep['year_within25'] = float((e <= 25).mean())
        rep['year_same_century'] = float((y.pred[ok] // 100 == y.year[ok] // 100).mean())
        # baseline: oracle style median (knows the true style)
        rep['baseline_true_style_median_mae'] = float((y['style'].map(st['median']) - y.year).abs().mean())
        rep['baseline_global_median_mae'] = float((gt.year.median() - y.year).abs().mean())
        y['century'] = y.year // 100 * 100
        rep['year_mae_by_century'] = (y[ok].assign(e=e).groupby('century').e.mean().round(1).to_dict())
        rep['year_signed_bias_by_century'] = (y[ok].assign(b=y.pred[ok] - y.year[ok]).groupby('century').b.mean()
                                              .round(1).to_dict())

    if s is not None and y is not None:
        j = s[['file', 'pred']].rename(columns={'pred': 'pstyle'}).merge(y[['file', 'pred']], on='file')
        j = j[j.pstyle.notna() & j.pred.notna()]
        inside = (j.pred >= j.pstyle.map(st['p25'])) & (j.pred <= j.pstyle.map(st['p75']))
        inside_wide = (j.pred >= j.pstyle.map(st['p01'])) & (j.pred <= j.pstyle.map(st['p99']))
        rep['consistency_iqr'] = float(inside.mean())
        rep['consistency_p01_p99'] = float(inside_wide.mean())

    out = ROOT / 'results' / f'eval__{mtag}__{stag}.json'
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
