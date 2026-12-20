"""Revision 1 (R2.13): recall/memorisation diagnostics (no human annotation).
- Title/artist recognition: free-text answer 'Title: ...; Artist: ...' matched to the WikiArt file name
  (artist slug; title slug) with token-set similarity (difflib ratio on normalised tokens >= 0.8 for artist,
  >= 0.7 for title). Year error and exact-year rate by recognition status.
- Edge crop (central 80%): paired change of year MAE vs the full image (signatures/dates are often near the border).
- Blank grey image: distribution of answers (prior year without visual information).
Output: results/rev1/memorization__<tag>.json
"""
import json, re, sys, difflib, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
norm = lambda s: re.sub(r'[^a-z0-9 ]', ' ', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()).split()
def sim(a, b):
    a, b = ' '.join(sorted(set(norm(a)))), ' '.join(sorted(set(norm(b))))
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0

def boot(x, g, rng, B=1000):
    ug = np.unique(g); gi = {k: np.where(g == k)[0] for k in ug}
    v = [np.nanmean(x[np.concatenate([gi[k] for k in rng.choice(ug, len(ug))])]) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def main(tag):
    rng = np.random.default_rng(0)
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
    base = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(ev.index).astype(float)
    y = ev.year.astype(float); err = (base - y).abs(); res = {}
    tp = ROOT / 'results' / 'raw' / f'{tag}__title__eval_sample.jsonl'
    if tp.exists():
        t = pd.read_json(tp, lines=True).drop_duplicates('file', keep='last').set_index('file').answer.reindex(ev.index).fillna('')
        art_true = ev.artist_slug.str.replace('-', ' ')
        title_true = ev.index.str.split('/').str[1].str.split('_', n=1).str[1].str.replace(r'(\(\d+\))?\.jpg$', '', regex=True).str.replace(r'-?\d{4}(-\d+)?$', '', regex=True).str.replace('-', ' ')
        ta = t.str.extract(r'(?i)artist\s*:\s*(.*)$')[0].fillna(''); tt = t.str.extract(r'(?i)title\s*:\s*(.*?)(;|artist|$)')[0].fillna('')
        art_ok = np.array([sim(a, b) >= 0.8 for a, b in zip(ta, art_true)])
        tit_ok = np.array([sim(a, b) >= 0.7 for a, b in zip(tt, title_true)]) & (title_true.str.len().values > 3)
        res['artist_recognised'] = float(art_ok.mean()); res['title_recognised'] = float(tit_ok.mean())
        for nm, m in [('artist recognised', art_ok), ('artist not recognised', ~art_ok), ('title recognised', tit_ok), ('title not recognised', ~tit_ok)]:
            e = err.values[m]; ex = (base.values[m] == y.values[m])
            res[nm] = dict(n=int(m.sum()), mae=float(np.nanmean(e)), mae_ci=boot(err.values.copy() * np.where(m, 1, np.nan), ev.artist_slug.values, rng),
                           exact=float(np.nanmean(ex)), medae=float(np.nanmedian(e)))
        # SigLIP baseline on the same strata (does recognition help beyond image similarity?)
        z = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
        es = (pd.Series(z['kNN-20'], index=z['files']).reindex(ev.index) - y).abs().values
        for nm, m in [('artist recognised', art_ok), ('artist not recognised', ~art_ok), ('title recognised', tit_ok), ('title not recognised', ~tit_ok)]:
            res[nm]['siglip_mae'] = float(np.nanmean(es[m]))
    cp = ROOT / 'results' / 'raw' / f'{tag}__crop80__eval_sample.jsonl'
    if cp.exists():
        c = pd.read_json(cp, lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(ev.index).astype(float)
        ec = (c - y).abs(); d = (ec - err).values
        res['crop80'] = dict(n=int(c.notna().sum()), mae_full=float(err.mean()), mae_crop=float(ec.mean()), delta=float(np.nanmean(d)),
                             delta_ci=boot(d, ev.artist_slug.values, rng), exact_full=float((base == y).mean()), exact_crop=float((c == y).mean()),
                             agree_within5=float(((c - base).abs() <= 5).mean()))
    bp = ROOT / 'results' / 'raw' / f'{tag}__blank__rev_steer280.jsonl'
    if bp.exists():
        b = pd.read_json(bp, lines=True).pred.astype(float)
        res['blank'] = dict(n=len(b), parse_fail=float(b.isna().mean()), median=float(b.median()), iqr=[float(b.quantile(.25)), float(b.quantile(.75))],
                            n_unique=int(b.nunique()), answers=b.value_counts().head(5).to_dict())
    json.dump(res, open(ROOT / 'results' / 'rev1' / f'memorization__{tag}.json', 'w'), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:3000])

if __name__ == '__main__':
    main(sys.argv[1])
