"""Revision 1 (R2.10, R2.11): paired, artist-clustered comparisons of year error.
(a) every MLLM vs SigLIP kNN-20 (artist-disjoint OOF) on the same images: micro and century-macro MAE differences;
(b) within-family size steps (adjacent sizes) for Qwen3-VL, Qwen2.5-VL, InternVL3; style accuracy steps likewise.
95% CIs from 2,000 artist-cluster bootstrap resamples; two-sided bootstrap p; Holm correction within each family of tests.
Output: results/rev1/stats_dating.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
y = ev.year.values; g = ev.artist_slug.values; cen = (y // 100).astype(int); sty = ev['style'].values
def ld(tag, task):
    return pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__{task}__full.jsonl', lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(ev.index).values
z = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
sig = pd.Series(z['kNN-20'], index=z['files']).reindex(ev.index).values
ug = np.unique(g); gi = {k: np.where(g == k)[0] for k in ug}; rng = np.random.default_rng(0)
BS = [np.concatenate([gi[k] for k in rng.choice(ug, len(ug))]) for _ in range(2000)]
def cmacro(e, idx): return pd.Series(e[idx]).groupby(cen[idx]).mean().mean()
def test(a, b, kind):
    ok = (~np.isnan(a) & ~np.isnan(b)) if kind != 'acc' else np.ones(len(a), bool)
    if kind == 'mae':
        ea, eb = np.abs(a - y), np.abs(b - y); f = lambda idx: np.nanmean(ea[idx]) - np.nanmean(eb[idx])
    elif kind == 'cmacro':
        ea, eb = np.abs(a - y), np.abs(b - y); f = lambda idx: cmacro(ea, idx[ok[idx]]) - cmacro(eb, idx[ok[idx]])
    else:
        ea, eb = (a == sty).astype(float), (b == sty).astype(float); f = lambda idx: ea[idx].mean() - eb[idx].mean()
    est = f(np.arange(len(y))); bs = np.array([f(i) for i in BS])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
M = ['Qwen3-VL-2B-Instruct', 'Qwen3-VL-4B-Instruct', 'Qwen3-VL-8B-Instruct', 'Qwen3-VL-32B-Instruct', 'Qwen2.5-VL-3B-Instruct',
     'Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-32B-Instruct', 'InternVL3-2B-hf', 'InternVL3-8B-hf', 'InternVL3-14B-hf',
     'InternVL3-38B-hf', 'llava-1.5-7b-hf', 'llava-onevision-qwen2-7b-ov-hf']
M += [m for m in ['Qwen3.5-9B', 'InternVL3_5-8B-HF'] if (ROOT / 'results' / 'raw' / f'{m}__year__full.jsonl').exists()]
rows = []
for m in M:
    p = ld(m, 'year').astype(float)
    for kind in ['mae', 'cmacro']:
        e, lo, hi, pv = test(p, sig, kind); rows.append(dict(family='vs SigLIP kNN', comparison=f'{m} - SigLIP', metric=kind, est=e, lo=lo, hi=hi, p=pv))
FAM = {'Qwen3-VL': M[0:4], 'Qwen2.5-VL': M[4:7], 'InternVL3': M[7:11]}  # size steps only within the original families
for f, ms in FAM.items():
    for a, b in zip(ms[1:], ms[:-1]):
        for kind, task in [('mae', 'year'), ('cmacro', 'year'), ('acc', 'style')]:
            e, lo, hi, pv = test(ld(a, task).astype(float) if task == 'year' else ld(a, task),
                                 ld(b, task).astype(float) if task == 'year' else ld(b, task), kind)
            rows.append(dict(family='size step', comparison=f'{a} - {b}', metric=kind, est=e, lo=lo, hi=hi, p=pv))
out = pd.DataFrame(rows)
out['p_holm'] = np.nan
for (fa, me), idx in out.groupby(['family', 'metric']).groups.items():
    out.loc[idx, 'p_holm'] = holm(out.loc[idx, 'p'].values)
out.to_csv(ROOT / 'results' / 'rev1' / 'stats_dating.csv', index=False)
print(out.round(3).to_string())
