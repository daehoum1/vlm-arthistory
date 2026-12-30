"""Aggregation of the intervention outputs (one source for every table and figure of the paper).
Resampling unit: creator (Wikidata) or artist (WikiArt); 2,000 draws, seed 0; the same draws are used for every condition,
task and model of a sample, so all differences are paired. Parse failures are excluded pairwise and counted.
Outputs: results/agg/conditions.csv (per condition, against no intervention) and results/agg/contrasts.csv."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import sys, json, warnings
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *
warnings.filterwarnings('ignore', category=RuntimeWarning)
B = 2000; med = pd.read_csv(P / 'data/style_time.csv', index_col=0)['median']
TAGS = [t for t in MODELS if raw_file(f'{t}__wd__year').exists() or raw_file(f'{t}__wa__year').exists()]
SAMPLES = {}
def sample(ds, sub):
    """data frame, bootstrap weights [B, n]"""
    if (ds, sub) not in SAMPLES:
        d = wikidata() if ds == 'wd' else wikiart('rev_remove')
        d = {'common': lambda x: x[x.common], 'strict': lambda x: x[x.common & x.strict], 'name_disjoint': lambda x: x[x.name_disjoint], 'mapped': lambda x: x[x.mapped],
             'all': lambda x: x, 'wa': lambda x: x, 'nox50': lambda x: x[x.common & ~x.placeholder_year],
             'held': lambda x: x[x.held], 'held_new': lambda x: x[x.held & ~x.cluster.isin(set(x[x.common].cluster))], 'held_strict': lambda x: x[x.held & x.strict]}[sub](d).set_index('file') if ds == 'wd' else d.set_index('file')
        u, g = np.unique(d.cluster.values, return_inverse=True); r = np.random.default_rng(0)
        W = np.stack([np.bincount(r.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)])[:, g].astype(np.float32)
        SAMPLES[ds, sub] = (d, W, g, len(u))
    return SAMPLES[ds, sub]
RAW = {}
def raw(tag, ds, task):
    if (tag, ds, task) not in RAW:
        f = raw_file(f'{tag}__{ds}__{task}')
        RAW[tag, ds, task] = pd.read_json(f, lines=True).drop_duplicates(['cond', 'file'], keep='last') if f.exists() else None
    return RAW[tag, ds, task]
PIV = {}
def pred(tag, ds, task, cond, idx):
    k = (tag, ds, task)
    if k not in PIV: r = raw(*k); PIV[k] = None if r is None else r.pivot(index='file', columns='cond', values='pred')
    p = PIV[k]
    if p is None or cond not in p: return None
    s = p[cond].reindex(idx); seen = set(raw(*k).loc[lambda d: d.cond == cond, 'file'])
    if not all(f in seen for f in idx): return None        # incomplete condition: never aggregate silently
    return s.values if task == 'style' else pd.to_numeric(s).values.astype(float)
class Est:                                                  # point estimate with paired bootstrap draws
    def __init__(s, x, b): s.x, s.b = float(x), np.asarray(b)
    def __sub__(s, o): return Est(s.x - o.x, s.b - o.b)
    def __mul__(s, c): return Est(s.x * c, s.b * c)
    __rmul__ = __mul__
    def __add__(s, o): return Est(s.x + o.x, s.b + o.b)
    @property
    def ci(s): return np.nanpercentile(s.b, [2.5, 97.5])
    @property
    def p(s): return min(1.0, 2 * (1 + min((s.b <= 0).sum(), (s.b >= 0).sum())) / (B + 1))
def mean(v, W, ok=None):
    v = np.asarray(v, float); ok = ~np.isnan(v) if ok is None else ok; x = np.where(ok, v, 0.0); w = W * ok
    return Est(x[ok].mean() if ok.any() else np.nan, (w @ x) / w.sum(1))
def corr(a, y, W, ok):
    a, y = np.where(ok, a, 0.0), np.where(ok, y, 0.0); a0, y0 = a - a[ok].mean(), y - y[ok].mean(); a0[~ok] = 0; y0[~ok] = 0
    def f(w): n = w.sum(-1); ma, my = w @ a0 / n, w @ y0 / n; return (w @ (a0 * y0) / n - ma * my) / np.sqrt((w @ a0 ** 2 / n - ma ** 2) * (w @ y0 ** 2 / n - my ** 2))
    return Est(f(ok.astype(float)[None])[0] if np.std(a[ok]) > 0 else np.nan, f(W * ok))
def put(r, k, e): r[k] = e.x; r[k + '_lo'], r[k + '_hi'] = e.ci
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); m = 0
    for i, j in enumerate(o): m = max(m, min(1, (len(p) - i) * p[j])); a[j] = m
    return a
def year_row(tag, ds, sub, cond):
    d, W, g, nc = sample(ds, sub); y = d.year.values.astype(float); b = pred(tag, ds, 'year', 'none', d.index); p = pred(tag, ds, 'year', cond, d.index)
    if p is None: return None
    ok = ~np.isnan(p) & ~np.isnan(b); r = dict(model=tag, ds=ds, sample=sub, task='year', cond=cond, n=len(d), n_valid=int(ok.sum()), clusters=nc, fail=float(np.isnan(p).mean()))
    if ok.sum() < 30: return r                              # (almost) no parsable answer: only the failure rate is defined
    e, e0 = np.where(ok, abs(p - y), np.nan), np.where(ok, abs(b - y), np.nan)
    put(r, 'mae', mean(e, W)); r['mae_none'] = np.nanmean(e0); put(r, 'd_mae', mean(e, W) - mean(e0, W)); put(r, 'r', corr(p, y, W, ok)); r['medae'] = np.nanmedian(e)
    put(r, 'shift', mean(np.where(ok, p - b, np.nan), W)); put(r, 'absshift', mean(np.where(ok, abs(p - b), np.nan), W)); r['changed'] = float((p[ok] != b[ok]).mean())
    put(r, 'within10_all', mean(np.nan_to_num(abs(p - y), nan=1e9) <= 10, W)); r['n_unique'] = int(pd.Series(p[ok]).nunique()); r['top_answer'] = float(pd.Series(p[ok]).value_counts(normalize=True).iloc[0])
    r['const_mae'] = float(np.abs(y - np.median(y)).mean()); r['mean_pred'] = float(np.nanmean(p)); return r
def style_row(tag, ds, sub, cond):
    d, W, g, nc = sample(ds, sub); s = d['style'].values; b = pred(tag, ds, 'style', 'none', d.index); p = pred(tag, ds, 'style', cond, d.index)
    if p is None: return None
    ok = pd.notna(p) & pd.notna(b); r = dict(model=tag, ds=ds, sample=sub, task='style', cond=cond, n=len(d), n_valid=int(ok.sum()), clusters=nc, fail=float(pd.isna(p).mean()))
    if ok.sum() < 30: return r
    c, c0 = (p == s).astype(float), (b == s).astype(float); put(r, 'acc', mean(c, W)); r['acc_none'] = c0.mean(); put(r, 'd_acc', 100 * (mean(c, W) - mean(c0, W)))
    v = ok.astype(float); v[v == 0] = np.nan
    tr = dict(changed=(p != b), cw=(b == s) & (p != s), wc=(b != s) & (p == s), ww=(b != s) & (p != s) & (p != b))
    for k, m in tr.items(): put(r, k, 100 * mean(m * v, W))
    assert abs(r['changed'] - r['cw'] - r['wc'] - r['ww']) < 1e-6
    mp, mb = pd.Series(p).map(med).values.astype(float), pd.Series(b).map(med).values.astype(float); put(r, 'shift', mean(mp - mb, W)); put(r, 'absshift', mean(abs(mp - mb), W)); return r
SUBS = {'wd': dict(year=['common', 'strict', 'nox50', 'name_disjoint', 'all'], style=['common', 'strict', 'nox50', 'mapped']), 'wa': dict(year=['wa'], style=['wa'])}
def job(a):                                                 # one (model, source, task, sample) in a worker process
    tag, ds, task, sub = a; r = raw(tag, ds, task)
    if r is None: return []
    return [x for x in ((year_row if task == 'year' else style_row)(tag, ds, sub, c) for c in r.cond.unique()) if x]
def main():
    from multiprocessing import Pool
    jobs = [(t, ds, k, sub) for t in TAGS for ds, d in SUBS.items() for k, l in d.items() for sub in l]
    with Pool(12) as pool: rows = [x for l in pool.imap(job, jobs, chunksize=1) for x in l]
    C = pd.DataFrame(rows); C.to_csv(T / 'results/agg/conditions.csv', index=False); print('conditions', len(C))
    # contrasts ------------------------------------------------------------------------------------------------
    out = []
    def ym(tag, ds, sub, conds, extra_ok=None):             # MAE estimates on the paintings valid under all conditions
        d, W, _, _ = sample(ds, sub); P_ = [pred(tag, ds, 'year', c, d.index) for c in conds]
        if any(p is None for p in P_): return None
        ok = np.all([~np.isnan(p) for p in P_], 0) & (True if extra_ok is None else extra_ok); return ok, [mean(np.where(ok, abs(p - d.year.values), np.nan), W) for p in P_]
    def sa(tag, ds, sub, conds):
        d, W, _, _ = sample(ds, sub); P_ = [pred(tag, ds, 'style', c, d.index) for c in conds]
        return None if any(p is None for p in P_) else [100 * mean((p == d['style'].values).astype(float), W) for p in P_]
    def add(fam, name, outcome, model, ds, sub, e, n): out.append(dict(family=fam, contrast=name, outcome=outcome, model=model, ds=ds, sample=sub, n=n, est=e.x, lo=e.ci[0], hi=e.ci[1], p=e.p))
    A, Z = 'Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'; tm, ct, p1 = 'rm|time|three|1', 'rm|pc2orth|three|1', 'rm|pc1|three|1'
    for ds, sub in [('wd', 'common'), ('wd', 'strict'), ('wd', 'nox50'), ('wd', 'name_disjoint'), ('wd', 'mapped'), ('wa', 'wa')]:
        for fam, c1, c2 in [('primary', tm, ct), ('time vs none', tm, 'none'), ('time vs matched', tm, 'mt|pc2orth|three|1'), ('time vs PC1', tm, p1), ('PC1 vs control', p1, ct), ('mid: time vs control', 'rm|time|mid|1', 'rm|pc2orth|mid|1'), ('dense: time vs control', 'rm|time|dense|1', 'rm|pc2orth|dense|1'),
                             ('period vs PCs', 'rm|period|three|1', 'rm|pcP|three|1'), ('style subspace vs PCs', 'rm|style|three|1', 'rm|pcS|three|1')]:
            d = sample(ds, sub)[0]; E = {}
            if sub != 'mapped' and all(t in TAGS for t in (A, Z)):
                q = {t: ym(t, ds, sub, ['none', c1, c2]) for t in TAGS}
                for t in TAGS:
                    if q[t]: ok, m = q[t]; add(fam, f'{c1} - {c2}', 'year MAE', t, ds, sub, m[1] - m[2], int(ok.sum()))
                if q[A] and q[Z]:
                    ok = q[A][0] & q[Z][0]; a, z = ym(A, ds, sub, ['none', c1, c2], ok)[1], ym(Z, ds, sub, ['none', c1, c2], ok)[1]
                    add(fam, f'({c1} - {c2}) {A} - {Z}', 'year MAE', 'difference', ds, sub, (a[1] - a[2]) - (z[1] - z[2]), int(ok.sum()))
            if sub != 'name_disjoint':
                q = {t: sa(t, ds, sub, ['none', c1, c2]) for t in TAGS}
                for t in TAGS:
                    if q[t]: add(fam, f'{c1} - {c2}', 'style acc', t, ds, sub, q[t][1] - q[t][2], len(d))
                if q.get(A) and q.get(Z): add(fam, f'({c1} - {c2}) {A} - {Z}', 'style acc', 'difference', ds, sub, (q[A][1] - q[A][2]) - (q[Z][1] - q[Z][2]), len(d))
    K = pd.DataFrame(out); K['p_holm'] = np.nan; prim = [A, Z, 'difference']
    if len(K):
        for (f, ds, sub), g in K[K.model.isin(prim)].groupby(['family', 'ds', 'sample']): K.loc[g.index, 'p_holm'] = holm(g.p)   # six tests per family
        K.to_csv(T / 'results/agg/contrasts.csv', index=False)
        print(K[(K.family == 'primary')].round(3).to_string())
if __name__ == '__main__': main()
