"""Revision 1: unified temporal-error-structure, dating and consistency analysis for all 13 models (CPU only).

Definitions (one source of truth; nc_1 Table 1 used |median(pred style) - painting year|, Table 8 used style-to-style):
  d_style(i) = |m(pred_i) - m(true_i)|   PRIMARY  (m = median year of a style, data/style_time.csv)
  d_year(i)  = |m(pred_i) - y_i|          secondary
computed on wrong, parsed style answers.
Baselines for the same wrong-answer set:
  uniform  : wrong style drawn uniformly from the 26 other styles
  freq     : wrong style drawn from the model's own marginal distribution of WRONG predictions, excluding the true style
  perm     : the model's wrong predictions permuted across wrong items (conflicts with the true style re-shuffled)
200 replicates each; p = share of replicates whose median <= the model's median. Artist-cluster bootstrap (2,000) CI
for the model median and for (model - perm) median difference. Family-conditioned: cross-family wrong answers only.
Dating: micro / century-macro / style-macro / artist-macro MAE, MedAE, within10/25, century acc, artist bootstrap CI.
Consistency (IQR membership, KDE-free): pred-style x pred-year and the reference pairings.
Outputs: results/rev1/errors_all.csv, dating_all.csv, consistency_all.csv
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'rev1'; OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['Qwen3-VL-2B-Instruct', 'Qwen3-VL-4B-Instruct', 'Qwen3-VL-8B-Instruct', 'Qwen3-VL-32B-Instruct',
          'Qwen2.5-VL-3B-Instruct', 'Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-32B-Instruct', 'InternVL3-2B-hf',
          'InternVL3-8B-hf', 'InternVL3-14B-hf', 'InternVL3-38B-hf', 'llava-1.5-7b-hf', 'llava-onevision-qwen2-7b-ov-hf']
MODELS += [m for m in ['Qwen3.5-9B', 'InternVL3_5-8B-HF'] if (ROOT / 'results' / 'raw' / f'{m}__style__full.jsonl').exists()]  # revision: newer generation
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
med = st['median']; KEYS = list(st.index)
fam = np.vectorize(H.fam)
B = 2000

def cluster_boot(groups, stat_fn, idx_all, rng, B=B):
    ug = np.unique(groups); gi = {g: idx_all[groups == g] for g in ug}
    return np.array([stat_fn(np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])) for _ in range(B)])

def load(tag, task, sample='full'):
    p = ROOT / 'results' / 'raw' / f'{tag}__{task}__{sample}.jsonl'
    return pd.read_json(p, lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(ev.index)

def error_rows(name, pred, true, years, groups, rng):
    ok = pred.notna().values & (pred.values != true)
    p, t, y, g = pred.values[ok], true[ok], years[ok], groups[ok]
    d = np.abs(med.reindex(p).values - med.reindex(t).values)
    dy = np.abs(med.reindex(p).values - y)
    cross = fam(p) != fam(t)
    marg = pd.Series(p).value_counts(normalize=True)
    def draw_uniform():
        return np.array([rng.choice([k for k in KEYS if k != tt]) for tt in t])
    def draw_freq():
        out = []
        for tt in t:
            m = marg.drop(tt, errors='ignore'); out.append(rng.choice(m.index, p=(m / m.sum()).values))
        return np.array(out)
    def draw_perm():
        q = rng.permutation(p)
        for _ in range(50):
            bad = np.where(q == t)[0]
            if not len(bad): break
            q[bad] = q[rng.permutation(bad)] if len(bad) > 1 else q[bad]
            if len(bad) == 1:
                j = rng.integers(len(q)); q[[bad[0], j]] = q[[j, bad[0]]]
        return q
    res = dict(model=name, n_wrong=int(ok.sum()), n_artists=len(np.unique(g)), median_d=np.median(d), mean_d=d.mean(),
               median_dyear=np.median(dy), share_cross_family=cross.mean(),
               median_d_crossfam=np.median(d[cross]) if cross.any() else np.nan)
    for bname, fn in [('uniform', draw_uniform), ('freq', draw_freq), ('perm', draw_perm)]:
        meds, medsc = [], []
        for _ in range(200):
            q = fn(); dq = np.abs(med.reindex(q).values - med.reindex(t).values)
            meds.append(np.median(dq)); medsc.append(np.median(dq[cross]) if cross.any() else np.nan)
        res[f'{bname}_median'] = np.mean(meds); res[f'{bname}_p'] = (np.sum(np.array(meds) <= res['median_d']) + 1) / 201
        res[f'{bname}_median_crossfam'] = np.nanmean(medsc)
    idx = np.arange(len(d))
    bs = cluster_boot(g, lambda ii: np.median(d[ii]), idx, rng)
    res['median_d_lo'], res['median_d_hi'] = np.percentile(bs, [2.5, 97.5])
    return res

def dating_rows(name, pred, rng):
    ok = pred.notna().values
    y, p = ev.year.values[ok], pred.values[ok]; e = np.abs(p - y)
    cen = (y // 100).astype(int); sty = ev['style'].values[ok]; art = ev.artist_slug.values[ok]
    r = dict(model=name, n=int(ok.sum()), parse_fail=1 - ok.mean(), mae_micro=e.mean(), medae=np.median(e),
             mae_century_macro=pd.Series(e).groupby(cen).mean().mean(), mae_style_macro=pd.Series(e).groupby(sty).mean().mean(),
             mae_artist_macro=pd.Series(e).groupby(art).mean().mean(), within10=(e <= 10).mean(), within25=(e <= 25).mean(),
             century_acc=((np.round(p) // 100) == cen).mean())
    idx = np.arange(len(e))
    bs = cluster_boot(art, lambda ii: e[ii].mean(), idx, rng)
    r['mae_lo'], r['mae_hi'] = np.percentile(bs, [2.5, 97.5])
    bs = cluster_boot(art, lambda ii: pd.Series(e[ii]).groupby(cen[ii]).mean().mean(), idx, rng, B=500)
    r['mae_cmacro_lo'], r['mae_cmacro_hi'] = np.percentile(bs, [2.5, 97.5])
    return r

def consistency_rows(name, ps, py, rng):
    ok = ps.notna().values & py.notna().values
    s_true, y_true = ev['style'].values[ok], ev.year.values[ok]; s_p, y_p = ps.values[ok], py.values[ok]
    inside = lambda s, y: ((y >= st.p25.reindex(s).values) & (y <= st.p75.reindex(s).values)).mean()
    pct = lambda s, y: np.mean(np.abs((y - st['median'].reindex(s).values) / (st.p75 - st.p25).reindex(s).values.clip(1)))
    r = dict(model=name, n=int(ok.sum()))
    for k, (s, y) in {'trueS_trueY': (s_true, y_true), 'predS_trueY': (s_p, y_true), 'trueS_predY': (s_true, y_p),
                      'predS_predY': (s_p, y_p), 'predS_shufY': (s_p, rng.permutation(y_p)),
                      'shufS_predY': (rng.permutation(s_p), y_p),
                      'randS_predY': (rng.choice(KEYS, len(y_p)), y_p)}.items():
        r[f'iqr_{k}'] = inside(s, y); r[f'normdev_{k}'] = pct(s, y)
    return r

def main():
    rng = np.random.default_rng(0)
    E, D, C = [], [], []
    for tag in MODELS:
        ps, py = load(tag, 'style'), load(tag, 'year')
        E.append(error_rows(tag, ps, ev['style'].values, ev.year.values, ev.artist_slug.values, rng))
        D.append(dating_rows(tag, py, rng)); C.append(consistency_rows(tag, ps, py, rng))
        print(tag, 'done', flush=True)
    for name, f in [('SigLIP kNN-20', 'oof_siglip_so400m'), ('CLIP kNN-20', 'oof_clip_l14')]:
        z = np.load(ROOT / 'results' / 'enc' / f'{f}.npz', allow_pickle=True)
        D.append(dating_rows(name, pd.Series(z['kNN-20'], index=z['files']).reindex(ev.index), rng))
    pd.DataFrame(E).to_csv(OUT / 'errors_all.csv', index=False)
    pd.DataFrame(D).to_csv(OUT / 'dating_all.csv', index=False)
    pd.DataFrame(C).to_csv(OUT / 'consistency_all.csv', index=False)
    print(pd.DataFrame(E).round(1)[['model', 'median_d', 'median_d_lo', 'median_d_hi', 'uniform_median', 'freq_median', 'perm_median', 'perm_p', 'median_d_crossfam', 'perm_median_crossfam']].to_string())
    print(pd.DataFrame(D).round(1)[['model', 'mae_micro', 'mae_lo', 'mae_hi', 'mae_century_macro', 'mae_style_macro', 'mae_artist_macro', 'medae']].to_string())

if __name__ == '__main__':
    main()
