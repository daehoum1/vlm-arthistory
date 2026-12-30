"""v10: window removal of the year axis on held-out paintings. Decision rule fixed in config/experiments_v10_confirm.yaml.
usage: 22_confirm.py [sample ...]   (default: held held_new held_strict)  -> results/agg/confirm.csv (default samples only)"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from importlib import import_module
S = import_module('10_stats'); from tcommon import *
MI = ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1'); subs = sys.argv[1:] or ['held', 'held_new', 'held_strict']; out = []
for sub in subs:
    d, W, _, nc = S.sample('wd', sub); y = d.year.values.astype(float); ok = {}
    for m in ('Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'):
        P_ = {c: S.pred(m, 'wd', 'year', c, d.index) for c in ['none', 'rm|time|three|1', 'rm|time|w2|1'] + [f'mi|{k}|w2|1' for k in MI]}
        miss = [c for c, p in P_.items() if p is None]; assert not miss, (m, sub, 'incomplete', miss)
        E = {c: S.mean(abs(p - y), W) for c, p in P_.items()}; t = E['rm|time|w2|1']
        def row(kind, name, e, **k): out.append(dict(sample=sub, n=len(d), creators=nc, model=m, kind=kind, name=name, est=e.x, lo=e.ci[0], hi=e.ci[1], p=e.p, **k)); return e.ci[0]
        for c, e in E.items(): row('mae', c, e, fail=float(np.isnan(P_[c]).mean()))
        inc = {c: row('increase', c, E[c] - E['none']) for c in list(E)[1:]}['rm|time|w2|1']
        los = [row('time_minus_control', k, t - E[f'mi|{k}|w2|1']) for k in MI]; ok[m] = bool(inc > 0 and min(los) > 0)
        top = max(MI, key=lambda k: E[f'mi|{k}|w2|1'].x); print(f'{sub:12s} {m:22s} n={len(d)} creators={nc} MAE {E["none"].x:.1f} -> {t.x:.1f}; controls {min(E[f"mi|{k}|w2|1"].x for k in MI):.1f} to {max(E[f"mi|{k}|w2|1"].x for k in MI):.1f}; minus strongest ({top}) {(t - E[f"mi|{top}|w2|1"]).x:.1f} {(t - E[f"mi|{top}|w2|1"]).ci.round(1)}; rule {ok[m]}')
    print(sub, 'CONFIRMED' if all(ok.values()) else 'NOT CONFIRMED', ok, '\n')
if not sys.argv[1:]: pd.DataFrame(out).to_csv(T / 'results/agg/confirm.csv', index=False)
