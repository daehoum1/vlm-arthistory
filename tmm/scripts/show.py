import sys, pandas as pd
m, ds, sub = sys.argv[1:4]; c = pd.read_csv(__file__.rsplit('/', 2)[0] + '/results/agg/conditions.csv'); c = c[(c['sample'] == sub) & (c.ds == ds) & c.model.str.startswith(m)]
y = c[c.task == 'year'][['cond', 'n_valid', 'mae', 'd_mae', 'd_mae_lo', 'd_mae_hi', 'r', 'shift', 'absshift', 'changed', 'n_unique', 'top_answer', 'mean_pred', 'const_mae', 'fail']]; print(y.round(3).sort_values('d_mae').to_string(index=False))
s = c[c.task == 'style'][['cond', 'acc', 'd_acc', 'd_acc_lo', 'd_acc_hi', 'changed', 'cw', 'wc', 'ww', 'shift', 'absshift', 'fail']]; print(s.round(3).sort_values('d_acc').to_string(index=False))
