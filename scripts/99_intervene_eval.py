"""Revision 1: evaluation of held-out interventions (results/intervene/<tag>__<run>.jsonl).
Spec names: none|<task>  or  add|<dir>|L<l>|<alpha>|<pos>|<task>  or  remove|<dir>|<layers>|<beta>|<task>.
Per spec: n, parse failure, mean/median answered year, mean per-image signed shift vs. the unsteered answer (same images),
share of images moving in the sign of alpha, MAE, century accuracy; style: accuracy, family accuracy, mean median-year of
the chosen style, mean shift of that quantity, temporal error distance (style-to-style). 95% artist-cluster bootstrap CI
for the mean shift. Output: results/rev1/intervene__<tag>__<run>.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy')
ROOT = Path(__file__).resolve().parents[1]
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0); med = st['median']
fam = np.vectorize(H.fam)

def boot_mean(x, groups, rng, B=1000):
    ok = ~np.isnan(x); x, groups = x[ok], groups[ok]
    ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
    bs = [x[np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])

def main(tag, run, sample='eval_sample'):
    d = pd.read_json(ROOT / 'results' / 'intervene' / f'{tag}__{run}.jsonl', lines=True).drop_duplicates(['spec', 'file'], keep='last')
    gt = pd.read_csv(ROOT / 'data' / f'{sample}.csv').set_index('file')
    if 'artist_slug' not in gt: gt['artist_slug'] = gt.get('creator_label', gt.index)
    rng = np.random.default_rng(0); rows = []
    bd = d
    if not (d.spec.str.startswith('none|')).any():  # runs without their own baseline share images with D1 (rev_steer280) or D6 (rev_remove)
        alt = {'D3': 'D1', 'D2': 'D1', 'D5': 'D1', 'D1b': 'D1', 'D6b': 'D6', 'D6c': 'D6'}[run]
        bd = pd.read_json(ROOT / 'results' / 'intervene' / f'{tag}__{alt}.jsonl', lines=True).drop_duplicates(['spec', 'file'], keep='last')
    base = {t: bd[bd.spec == f'none|{t}'].set_index('file').pred for t in ['year', 'style']}
    for spec, g in d.groupby('spec'):
        parts = spec.split('|'); task = parts[-1]
        g = g.set_index('file'); gg = gt.loc[g.index]
        r = dict(spec=spec, mode=parts[0], dir=parts[1] if len(parts) > 2 else 'none', where=parts[2] if len(parts) > 2 else '',
                 strength=float(parts[3]) if len(parts) > 3 else 0.0, pos=parts[4] if len(parts) == 6 else 'all', task=task,
                 n=len(g), parse_fail=float(g.pred.isna().mean()))
        if task == 'year':
            p = pd.to_numeric(g.pred, errors='coerce').values; y = gg.year.values
            b = pd.to_numeric(base['year'].reindex(g.index), errors='coerce').values if len(base['year']) else np.full(len(p), np.nan)
            sh = p - b
            r.update(mean_year=np.nanmean(p), median_year=np.nanmedian(p), mae=np.nanmean(np.abs(p - y)),
                     medae=np.nanmedian(np.abs(p - y)), century_acc=np.nanmean((np.round(p) // 100) == (y // 100)),
                     mean_shift=np.nanmean(sh), median_shift=np.nanmedian(sh),
                     share_moved_with_sign=np.nanmean(np.sign(sh) == np.sign(r['strength'])) if r['strength'] else np.nan,
                     share_unchanged=np.nanmean(sh == 0))
        else:
            p = g.pred.values; t = gg['style'].values; ok = pd.notna(p)
            my = pd.Series(p).map(med).values; b = base['style'].reindex(g.index).map(med).values
            wrong = ok & (p != t)
            r.update(acc=float((p == t).mean()), family_acc=float((fam(np.where(ok, p, 'x')) == fam(t)).mean()),
                     mean_year=np.nanmean(my), mean_shift=np.nanmean(my - b),
                     share_changed=float((pd.Series(p).values != base['style'].reindex(g.index).values).mean()),
                     err_dist=np.median(np.abs(med.reindex(p[wrong]).values - med.reindex(t[wrong]).values)) if wrong.any() else np.nan)
            sh = my - b
        if r['mode'] != 'none':
            lo, hi = boot_mean(sh.astype(float), gg.artist_slug.values, rng); r['shift_lo'], r['shift_hi'] = lo, hi
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(['task', 'dir', 'where', 'pos', 'strength'])
    out.to_csv(ROOT / 'results' / 'rev1' / f'intervene__{tag}__{run}.csv', index=False)
    return out

if __name__ == '__main__':
    o = main(*sys.argv[1:])
    cols = [c for c in ['spec', 'n', 'parse_fail', 'mean_year', 'mean_shift', 'shift_lo', 'shift_hi', 'share_moved_with_sign', 'mae', 'acc', 'family_acc', 'err_dist'] if c in o]
    print(o[cols].round(3).to_string())
