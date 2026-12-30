"""Answer-format control: four-digit year vs. A/B question about a fixed threshold, and number copying.
Balanced accuracy averages the two letter orders per painting first (they are not independent samples). Outputs
results/agg/format.csv (levels) and results/agg/format_contrasts.csv (changes, controls, format difference)."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); from tcommon import *
def ba(c, pos, W):                                      # c: correctness in [0,1] (nan = excluded), pos: class indicator
    ok = ~np.isnan(c); a, b = S.mean(np.where(pos & ok, c, np.nan), W), S.mean(np.where(~pos & ok, c, np.nan), W); return 0.5 * (a + b)
def auc(m, pos, W):                                     # weighted AUC of the semantic margin (ties count one half)
    ok = ~np.isnan(m); m, pos, W = m[ok], pos[ok], W[:, ok]; u, inv = np.unique(m, return_inverse=True)
    def f(w):
        p = np.zeros((len(w), len(u))); n = np.zeros_like(p); np.add.at(p.T, inv, (w * pos).T); np.add.at(n.T, inv, (w * ~pos).T); cn = np.cumsum(n, 1) - n / 2
        return (p * cn).sum(1) / (p.sum(1) * n.sum(1))
    return S.Est(f(np.ones((1, len(m))))[0], f(W))
def main():
    rows, con = [], []
    for ds, subs in [('wd', ['common', 'strict']), ('wa', ['wa'])]:
        for sub in subs:
            for tag in S.TAGS:
                d, W, g, nc = S.sample(ds, sub); y = d.year.values.astype(float); CP = {}
                for Th in (T1, T2):
                    r0, r1 = S.raw(tag, ds, f'ab{Th}'), S.raw(tag, ds, f'ba{Th}')
                    if r0 is None or r1 is None: continue
                    pos = y < Th; E = {}
                    fl = {k: r.assign(m=[np.nan if not isinstance(z, list) else z[0] - z[1] for z in r.fl]).pivot(index='file', columns='cond', values='m') for k, r in (('ab', r0), ('ba', r1))}
                    for c in r0.cond.unique():
                        a, b = S.pred(tag, ds, f'ab{Th}', c, d.index), S.pred(tag, ds, f'ba{Th}', c, d.index); q = S.pred(tag, ds, 'year', c, d.index)
                        if a is None or b is None: continue
                        ca, cb = np.where(np.isnan(a), np.nan, a == pos), np.where(np.isnan(b), np.nan, b == pos); cc = np.nanmean(np.stack([ca, cb]), 0)
                        r = dict(model=tag, ds=ds, sample=sub, T=Th, cond=c, n=len(d), n_before=int(pos.sum()), n_after=int((~pos).sum()), order_disagree=float((a != b)[~np.isnan(a) & ~np.isnan(b)].mean()), ab_fail=float(np.mean(np.r_[np.isnan(a), np.isnan(b)])))
                        e = dict(ab=ba(cc, pos, W)); S.put(r, 'ba_ab', e['ab']); r['before_ab'] = float(np.nanmean(np.r_[a, b]))
                        mg = (fl['ab'][c].reindex(d.index).values - fl['ba'][c].reindex(d.index).values) / 2; e['auc'] = auc(mg, pos, W); S.put(r, 'auc_ab', e['auc'])
                        if q is not None:
                            cy = np.where(np.isnan(q), np.nan, (q < Th) == pos); e['yr'] = ba(cy, pos, W); S.put(r, 'ba_year', e['yr']); r['before_year'] = float(np.nanmean(q < Th)); e['yauc'] = auc(-q, pos, W); S.put(r, 'auc_year', e['yauc'])
                        E[c] = e; rows.append(r)
                    def add(n, e): con.append(dict(model=tag, ds=ds, sample=sub, T=Th, contrast=n, est=e.x, lo=e.ci[0], hi=e.ci[1], p=e.p))
                    for c in [k for k in E if k != 'none']:
                        for m in ('ab', 'yr', 'auc', 'yauc'):
                            if m in E[c]: add(f'{m}: {c} - none', E[c][m] - E['none'][m])
                        if 'yr' in E[c]: add(f'format difference (year - A/B): {c} - none', (E[c]['yr'] - E['none']['yr']) - (E[c]['ab'] - E['none']['ab']))
                    for c1, c2 in [('rm|time|three|1', 'rm|pc2orth|three|1'), ('rm|time|three|1', 'mt|pc2orth|three|1'), ('rm|time|three|1', 'rm|pc1|three|1')]:
                        if c1 in E and c2 in E:
                            for m in ('ab', 'yr', 'auc'): add(f'{m}: {c1} - {c2}', E[c1][m] - E[c2][m])
                            add(f'format difference (year - A/B): {c1} - {c2}', (E[c1]['yr'] - E[c2]['yr']) - (E[c1]['ab'] - E[c2]['ab']))
                r = S.raw(tag, ds, 'copy')
                if r is not None:
                    n = d.copy_n.values.astype(float)
                    for c in r.cond.unique():
                        p = S.pred(tag, ds, 'copy', c, d.index)
                        if p is None: continue
                        x = dict(model=tag, ds=ds, sample=sub, T=0, cond=c, n=len(d), copy_fail=float(np.isnan(p).mean())); S.put(x, 'copy_exact', S.mean((p == n).astype(float), W)); x['copy_mae'] = float(np.nanmean(abs(p - n))); rows.append(x)
    pd.DataFrame(rows).to_csv(T / 'results/agg/format.csv', index=False); pd.DataFrame(con).to_csv(T / 'results/agg/format_contrasts.csv', index=False); print(len(rows), len(con))
if __name__ == '__main__': main()
