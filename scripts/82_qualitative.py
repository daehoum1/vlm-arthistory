"""Revision 1 (R2.15): qualitative examples, Qwen3-VL-8B. Selection rule (no cherry-picking): among paintings dated
before 1870 (public domain in most jurisdictions; reproductions of 2-D public-domain works), one example per category
is drawn at random with seed 0. Categories: correct style & year within 10 y; year within 10 y but wrong style; style
correct but year off by > 50 y; both wrong; wrong-family answer fixed by re-ranking; correct answer broken by re-ranking.
Output: paper/figures/qual.pdf and results/rev1/qualitative_examples.csv"""
from pathlib import Path
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).parent)); from common import STYLE_NAMES
ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'paper' / 'figures').mkdir(parents=True, exist_ok=True); (ROOT / 'paper' / 'tables').mkdir(parents=True, exist_ok=True); WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
tag = 'Qwen3-VL-8B-Instruct'
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
py = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index)
ps = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__style__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index)
rr = pd.read_csv(ROOT / 'results' / 'rev1' / f'rq6rev_preds__{tag}.csv', index_col=0).reindex(ev.index)
b, k, t = rr['A greedy-equivalent option argmax'], rr['I KDE re-ranking, own year (nested)'], rr['true']
e = (py - ev.year).abs(); old = ev.year < 1870
C = [('Style correct, year within 10 y', old & (ps == ev['style']) & (e <= 10)),
     ('Year within 10 y, style wrong', old & (ps != ev['style']) & (e <= 10)),
     ('Style correct, year off by >50 y', old & (ps == ev['style']) & (e > 50)),
     ('Both wrong', old & (ps != ev['style']) & (e > 50)),
     ('Fixed by re-ranking', old & (b != t) & (k == t)),
     ('Broken by re-ranking', old & (b == t) & (k != t))]
rng = np.random.default_rng(0); rows = []
fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.6))
for a, (nm, m) in zip(ax.ravel(), C):
    idx = ev.index[m.values]; f = idx[rng.integers(len(idx))]
    r = ev.loc[f]; name = f.split('/')[1]
    artist = r.artist_slug.replace('-', ' ').title(); title = name.split('_', 1)[1].rsplit('.', 1)[0].replace('-', ' ')
    rows.append(dict(category=nm, n_candidates=len(idx), file=f, artist=artist, title=title, year=r.year, style=r['style'],
                     pred_year=py[f], pred_style=ps[f], option_argmax=b[f], reranked=k[f]))
    im = Image.open(WA / r['path']).convert('RGB'); im.thumbnail((400, 400))
    a.imshow(im); a.axis('off')
    txt = (f"{nm}\n{artist}, {r.year}\nTrue: {STYLE_NAMES[r['style']]}\nAnswer: {STYLE_NAMES.get(ps[f], ps[f])}, {int(py[f]) if pd.notna(py[f]) else 'n/a'}")
    if nm.endswith('re-ranking'):
        txt = (f"{nm}\n{artist}, {r.year}\nTrue: {STYLE_NAMES[r['style']]}\nOption score: {STYLE_NAMES.get(b[f], b[f])}; year {int(py[f]) if pd.notna(py[f]) else 'n/a'}"
               f"\nRe-ranked: {STYLE_NAMES.get(k[f], k[f])}")
    a.set_title(txt, fontsize=6.3, loc='left')
fig.tight_layout(); fig.savefig(ROOT / 'paper' / 'figures' / 'qual.pdf', dpi=200); plt.close(fig)
pd.DataFrame(rows).to_csv(ROOT / 'results' / 'rev1' / 'qualitative_examples.csv', index=False)
print(pd.DataFrame(rows)[['category', 'n_candidates', 'artist', 'year', 'style', 'pred_year', 'pred_style', 'reranked']].to_string())
