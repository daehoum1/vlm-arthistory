"""Evaluate MLLMs on the Wikidata/Commons sample (2nd source).
Year: MAE/MedAE/within10/25 overall, by century, and excluding placeholder-like years (multiples of 50).
Style: on the subset whose Wikidata movement maps exactly onto one of the 27 WikiArt classes (common.parse_style
exact/alias match of the movement label). Also the temporal distance of wrong styles (style medians from WikiArt).
Compared with SigLIP kNN trained on WikiArt (results/enc/wd_siglip_pred.npz).
Output: results/wd_eval.csv
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import parse_style
ROOT = Path(__file__).resolve().parents[1]
wd = pd.read_csv(ROOT / 'data' / 'wd_sample.csv').set_index('file')
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)['median']
wd['style'] = [s if how in ('exact',) else None for s, how in (parse_style(str(m)) for m in wd.movement)]
sig = np.load(ROOT / 'results' / 'enc' / 'wd_siglip_pred.npz', allow_pickle=True)
wd['siglip'] = pd.Series(sig['knn'], index=sig['files'])
def ym(y, p, **kw):
    e = np.abs(p - y)
    return dict(**kw, n=len(e), mae=e.mean(), medae=np.median(e), within10=(e <= 10).mean(), within25=(e <= 25).mean())
rows = []
ok = ~wd.placeholder_year
rows.append(ym(wd.year, wd.siglip, model='SigLIP kNN (WikiArt-trained)', subset='all'))
rows.append(ym(wd.year[ok], wd.siglip[ok], model='SigLIP kNN (WikiArt-trained)', subset='no placeholder'))
for f in sorted(glob.glob(str(ROOT / 'results' / 'raw' / '*__year__wd_sample.jsonl'))):
    tag = Path(f).name.split('__')[0]
    p = pd.read_json(f, lines=True).set_index('file').pred.reindex(wd.index)
    m = p.notna()
    r = ym(wd.year[m], p[m], model=tag, subset='all'); r['parse_fail'] = 1 - m.mean(); rows.append(r)
    rows.append(ym(wd.year[m & ok], p[m & ok], model=tag, subset='no placeholder'))
    sf = ROOT / 'results' / 'raw' / f'{tag}__style__wd_sample.jsonl'
    if sf.exists():
        s = pd.read_json(sf, lines=True).set_index('file').pred.reindex(wd.index)
        k = wd['style'].notna()
        wrong = k & (s != wd['style']) & s.notna()
        rng = np.random.default_rng(0)
        rand = np.array([abs(st[rng.choice([c for c in st.index if c != t])] - st[t]) for t in wd['style'][wrong]])
        rows.append(dict(model=tag, subset='style (mapped movements)', n=int(k.sum()), style_acc=(s[k] == wd['style'][k]).mean(),
                         err_time_dist_median=np.median(np.abs(s[wrong].map(st) - wd['style'][wrong].map(st))),
                         rand_wrong_time_dist_median=np.median(rand)))
out = pd.DataFrame(rows).round(3); out.to_csv(ROOT / 'results' / 'wd_eval.csv', index=False)
print(out.to_string())
print('mapped style counts:', wd['style'].value_counts().to_dict())
