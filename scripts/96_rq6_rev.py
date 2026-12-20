"""Revision 1 (R1.9, R2.6-2.8, R2.10): temporal re-ranking with NESTED artist-disjoint validation, sensitivity,
alternative baselines and shuffled-year variants.

Scores: s_k(x) = sum of token log-probs of option k after the style prompt (teacher forcing, no EOS), normalised over
the 27 options (softmax). Length-normalised variant: mean token log-prob.
Temporal term: log q(yhat | s) with q a Gaussian KDE on a 1-year grid [1150, 2050]:
  q_h(y|s) = (1/n_s) sum_j N(y; y_j, h^2), renormalised over the grid, plus a floor eps (default 1e-6) and renormalised;
  a style with <2 reference years in a split gets a uniform density (logged).
  Gaussian variant: N(y; mean_s, sd_s^2).
Re-ranking: argmax_k log p(k|x) + lam * log q(yhat|k)   (heuristic log-score fusion; NOT a Bayesian posterior because
the style and year answers of one model on one image are not conditionally independent).
Nested protocol: outer GroupKFold(5) by artist. Inside the outer-training images, inner GroupKFold(4) by artist; for each
inner split the KDE uses dated WikiArt images outside the eval sample whose artist is in neither the outer-test nor the
inner-validation fold. (lam,h) maximise summed inner-validation accuracy; the outer KDE excludes only outer-test artists.
Outputs: results/rev1/rq6rev__<tag>.json, rq6rev_grid__<tag>.csv (outer-test accuracy for every (lam,h): sensitivity only)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy')
ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(1150, 2051)
LAMS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12]
HS = [5, 10, 15, 25, 40]
fam = np.vectorize(H.fam)

def logdens_table(ref, keys, h, eps=1e-6, kind='kde'):
    T = np.zeros((len(keys), len(GRID)))
    for j, k in enumerate(keys):
        ys = ref[k]
        if len(ys) < 2:  # no reference years for this style in this split: uninformative (uniform) density
            T[j] = -np.log(len(GRID)); continue
        if kind == 'kde':
            d = np.exp(-0.5 * ((GRID[:, None] - ys[None, :]) / h) ** 2).sum(1)
        else:
            d = np.exp(-0.5 * ((GRID - ys.mean()) / max(ys.std(), 1.0)) ** 2)
        d = d / d.sum() + eps
        T[j] = np.log(d / d.sum())
    return T  # [K, grid]

def look(T, yhat):
    yi = np.clip(np.round(yhat).astype(int), GRID[0], GRID[-1]) - GRID[0]
    return T[:, yi].T  # [N, K]

def refs(pool, keys, excl):
    rd = pool[~pool.artist_slug.isin(excl)]
    return {k: rd.year[rd['style'] == k].values.astype(float) for k in keys}

def acc(pred, true): return float((pred == true).mean())
def bacc(pred, true): return float(np.mean([(pred[true == k] == k).mean() for k in np.unique(true)]))

def paired_stats(pred, base, true, groups, rng, B=2000):
    d = (pred == true).astype(float) - (base == true).astype(float)
    n01, n10 = int(((pred == true) & (base != true)).sum()), int(((pred != true) & (base == true)).sum())
    ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
    bs = [d[np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(B)]
    return dict(delta=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p_boot=float(2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0))),
                fixed=n01, broken=n10, mcnemar_p=float(binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0,
                check_delta_from_counts=(n01 - n10) / len(d))

def shuffle_within(y, labels, rng):
    out = y.copy()
    for l in np.unique(labels):
        idx = np.where(labels == l)[0]; out[idx] = y[rng.permutation(idx)]
    return out

def main(tag):
    rng = np.random.default_rng(0)
    z = np.load(ROOT / 'results' / 'scores' / f'{tag}.npz', allow_pickle=True)
    keys = z['keys']; kidx = {k: i for i, k in enumerate(keys)}
    raw = z['logp']; lp = raw - np.logaddexp.reduce(raw, 1, keepdims=True)
    lpn = raw / z['ntok'][None, :]; lpn = lpn - np.logaddexp.reduce(lpn, 1, keepdims=True)
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    true = ev['style'].map(kidx).values; g = ev.artist_slug.values; ytrue = ev.year.values.astype(float)
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    pool = meta[meta.year.notna() & ~meta.file.isin(set(ev.index))]
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index).values.astype(float)
    gen = np.where(np.isnan(gen), np.nanmedian(gen), gen)
    sig = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
    sigy = pd.Series(sig['kNN-20'], index=sig['files']).reindex(ev.index).values
    outer = list(GroupKFold(5).split(lp, true, g))
    # ---- precompute KDE tables: outer (excl. outer test artists) and inner (excl. outer test + inner val artists)
    tabs = {}
    for o, (tr, te) in enumerate(outer):
        ref_o = refs(pool, keys, set(g[te]))
        for h in HS: tabs[('o', o, h)] = logdens_table(ref_o, keys, h)
        tabs[('o', o, 'gauss')] = logdens_table(ref_o, keys, 15, kind='gauss')
        for eps in [1e-8, 1e-4]: tabs[('o', o, 15, eps)] = logdens_table(ref_o, keys, 15, eps=eps)
        tabs[('prior', o)] = np.log(np.array([len(ref_o[k]) for k in keys]) / sum(len(ref_o[k]) for k in keys))
        inner = list(GroupKFold(4).split(tr, tr, g[tr]))
        for i, (itr, iva) in enumerate(inner):
            ref_i = refs(pool, keys, set(g[te]) | set(g[tr][iva]))
            for h in HS: tabs[('i', o, i, h)] = logdens_table(ref_i, keys, h)
            tabs[('i', o, i, 'gauss')] = logdens_table(ref_i, keys, 15, kind='gauss')
        tabs[('inner', o)] = inner
    def nested(yhat, base_lp=lp, kinds=HS, fixed=None):
        pred = np.zeros(len(true), int); chosen = []
        for o, (tr, te) in enumerate(outer):
            if fixed is None:
                best, bacc_ = None, -1
                for h in kinds:
                    for lam in LAMS:
                        a = 0
                        for i, (itr, iva) in enumerate(tabs[('inner', o)]):
                            idx = tr[iva]
                            a += ((base_lp[idx] + lam * look(tabs[('i', o, i, h)], yhat[idx])).argmax(1) == true[idx]).sum()
                        if a > bacc_: best, bacc_ = (lam, h), a
            else:
                best = fixed
            chosen.append(best)
            pred[te] = (base_lp[te] + best[0] * look(tabs[('o', o, best[1])], yhat[te])).argmax(1)
        return pred, chosen
    base = lp.argmax(1)
    res = {'n': len(true), 'n_artists': int(len(np.unique(g)))}
    PRED = {}
    def record(name, pred, chosen=None, extra=None):
        r = dict(acc=acc(pred, true), bacc=bacc(pred, true), family_acc=float((fam(keys[pred]) == fam(keys[true])).mean()))
        r.update(paired_stats(pred, base, true, g, rng))
        fo = fam(keys[base]) == fam(keys[true])
        r['delta_family_wrong'] = float((pred[~fo] == true[~fo]).mean() - (base[~fo] == true[~fo]).mean())
        r['delta_family_correct'] = float((pred[fo] == true[fo]).mean() - (base[fo] == true[fo]).mean())
        if chosen is not None: r['chosen'] = [list(map(float, c)) if not isinstance(c[1], str) else [float(c[0]), c[1]] for c in chosen]
        if extra: r.update(extra)
        res[name] = r; PRED[name] = np.asarray(pred); print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('acc', 'delta', 'ci', 'mcnemar_p', 'chosen')}, flush=True)
    record('A greedy-equivalent option argmax', base)
    record('C length-normalised option argmax', lpn.argmax(1))
    p_gen, ch_gen = nested(gen); record('I KDE re-ranking, own year (nested)', p_gen, ch_gen)
    p_gau, ch = nested(gen, kinds=['gauss']); record('H Gaussian re-ranking, own year (nested)', p_gau, ch)
    p, ch = nested(gen, base_lp=lpn); record('I+C KDE re-ranking on length-normalised scores', p, ch)
    p, ch = nested(sigy); record('KDE re-ranking, SigLIP kNN year (nested)', p, ch)
    p, ch = nested(ytrue); record('Oracle-year reference (nested)', p, ch)
    # year-only: argmax log q(yhat|k) + log prior
    for pr in ['uniform', 'train prior']:
        pred = np.zeros(len(true), int)
        for o, (tr, te) in enumerate(outer):
            ld = look(tabs[('o', o, 15)], gen[te]) + (tabs[('prior', o)] if pr == 'train prior' else 0)
            pred[te] = ld.argmax(1)
        record(f'D year-only ({pr}, h=15)', pred)
    # floors
    lam_med = float(np.median([c[0] for c in ch_gen])); h_med = float(np.median([c[1] for c in ch_gen]))
    for eps in [1e-8, 1e-4]:
        pred = np.zeros(len(true), int)
        for o, (tr, te) in enumerate(outer):
            pred[te] = (lp[te] + lam_med * look(tabs[('o', o, 15, eps)], gen[te])).argmax(1)
        record(f'floor eps={eps:g} (lam={lam_med:g}, h=15)', pred)
    # shuffles (20 seeds): global with fixed (lam,h) from own-year nested selection; global re-tuned; within style; within family
    fixed = (lam_med, h_med)
    for sname, fn in [('global shuffle, fixed lam/h', lambda r: r.permutation(gen)),
                      ('within-style shuffle, fixed lam/h (offline diagnostic)', lambda r: shuffle_within(gen, true, r)),
                      ('within-family shuffle, fixed lam/h (offline diagnostic)', lambda r: shuffle_within(gen, fam(keys[true]), r))]:
        accs = []
        for s in range(20):
            pr_, _ = nested(fn(np.random.default_rng(100 + s)), fixed=fixed); accs.append(acc(pr_, true))
        res[sname] = dict(acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs)), acc_min=float(np.min(accs)),
                          acc_max=float(np.max(accs)), delta_mean=float(np.mean(accs) - acc(base, true)), seeds=20, fixed=list(fixed))
        print(sname, res[sname], flush=True)
    accs = []
    for s in range(5):
        pr_, _ = nested(np.random.default_rng(200 + s).permutation(gen)); accs.append(acc(pr_, true))
    res['global shuffle, re-tuned (nested)'] = dict(acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs)), seeds=5,
                                                    delta_mean=float(np.mean(accs) - acc(base, true)))
    print('global shuffle retuned', res['global shuffle, re-tuned (nested)'], flush=True)
    # K learned calibration: multinomial LR on [log p(k|x), log q(yhat|k)] trained on outer-train eval images (supervised)
    pred = np.zeros(len(true), int)
    for o, (tr, te) in enumerate(outer):
        F = np.hstack([lp, look(tabs[('o', o, 15)], gen)])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], true[tr]); pred[te] = clf.classes_[clf.predict_proba(F[te]).argmax(1)]
    record('K learned calibration (LR on scores + temporal log-density; uses labels of other artists)', pred)
    pred = np.zeros(len(true), int)
    for o, (tr, te) in enumerate(outer):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(lp[tr], true[tr]); pred[te] = clf.classes_[clf.predict_proba(lp[te]).argmax(1)]
    record('K0 learned calibration without temporal term (LR on scores only)', pred)
    # G prompt ensemble: majority vote of base + 3 prompt variants (greedy answers); ties -> base prompt
    V = {}
    for v in ['full', 'full_styleRev', 'full_styleShuf', 'full_styleB']:
        V[v] = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__style__{v}.jsonl', lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(ev.index).values
    votes = np.stack(list(V.values()), 1); pe = []
    for row in votes:
        c = pd.Series([x for x in row if x is not None]).value_counts()
        pe.append(row[0] if (len(c) == 0 or (len(c) > 1 and c.iloc[0] == c.iloc[1] and row[0] in c.index[:2])) else c.index[0])
    pe = np.array([kidx.get(x, -1) for x in pe]); record('G prompt ensemble (4 prompts, majority vote)', pe)
    # J hidden-state probe (supervised, artist-disjoint OOF; best style layer from nc_1 Table 4)
    hp = ROOT / 'results' / 'rev1' / f'probe_style_oof__{tag}.npy'
    if hp.exists():
        record('J hidden-state style probe (supervised ridge, OOF)', np.load(hp))
    # E/F prompting baselines (greedy answers)
    for nm, f in [('E year-conditioned prompting (own year in prompt)', f'{tag}__styleYearCond__eval_sample.jsonl'),
                  ('F joint style+year prompt', f'{tag}__joint__eval_sample.jsonl')]:
        fp = ROOT / 'results' / 'raw' / f
        if fp.exists():
            d = pd.read_json(fp, lines=True).drop_duplicates('file', keep='last').set_index('file')
            col = 'pred' if 'pred' in d else 'pred_style'
            pp = d[col].reindex(ev.index).values
            if pd.notna(pp).mean() > 0.99 and len(d) == len(ev):
                record(nm, np.array([kidx.get(x, -1) for x in pp]))
    # sensitivity grid (outer-test accuracy per (lam,h); for display only, not for selection)
    grid = []
    for h in HS:
        for lam in LAMS:
            pr_ = np.zeros(len(true), int)
            for o, (tr, te) in enumerate(outer):
                pr_[te] = (lp[te] + lam * look(tabs[('o', o, h)], gen[te])).argmax(1)
            grid.append(dict(h=h, lam=lam, acc=acc(pr_, true)))
    pd.DataFrame(grid).to_csv(ROOT / 'results' / 'rev1' / f'rq6rev_grid__{tag}.csv', index=False)
    res['fixed_for_transfer'] = dict(lam=lam_med, h=h_med)
    json.dump(res, open(ROOT / 'results' / 'rev1' / f'rq6rev__{tag}.json', 'w'), indent=1, default=str)
    pd.DataFrame({k: keys[np.clip(v, 0, len(keys) - 1)] for k, v in PRED.items()}, index=ev.index).assign(true=keys[true]).to_csv(
        ROOT / 'results' / 'rev1' / f'rq6rev_preds__{tag}.csv')

if __name__ == '__main__':
    main(sys.argv[1])
