import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0]); from importlib import import_module
S = import_module('10_stats'); import pandas as pd; m = sys.argv[1]; R = []
for w in ('s1', 's2', 's3', 'w1', 'w2', 'w3', 'densex'):
    for c in [f'rm|time|{w}|1'] + [f'mi|{d}|{w}|1' for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')]:
        y, s = S.year_row(m, 'wd', 'common', c), S.style_row(m, 'wd', 'common', c)
        if y or s: R.append(dict(cond=c, d_mae=y and y['d_mae'], y_lo=y and y['d_mae_lo'], y_hi=y and y['d_mae_hi'], r=y and y['r'], d_acc=s and s['d_acc'], s_lo=s and s['d_acc_lo'], s_hi=s and s['d_acc_hi'], changed=s and s['changed'], period=s and s['shift']))
for c in ('pl|time|three|1', 'pg|time|three|1', 'pl|time|w2|1', 'pg|time|w2|1'):
    y, s = S.year_row(m, 'wd', 'common', c), S.style_row(m, 'wd', 'common', c)
    if y: R.append(dict(cond=c, d_mae=y['d_mae'], y_lo=y['d_mae_lo'], y_hi=y['d_mae_hi'], r=y['r'], d_acc=s['d_acc'], s_lo=s['d_acc_lo'], s_hi=s['d_acc_hi'], changed=s['changed'], period=s['shift']))
print(pd.DataFrame(R).astype({'d_mae': float}).round(2).to_string(index=False))
