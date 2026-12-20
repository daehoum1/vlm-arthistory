"""R2.11 follow-up: internal analyses across Qwen3-VL sizes (2B, 8B, 32B) + InternVL3-8B, one summary table.
Columns: layers; best last-token year probe (layer/relative depth, MAE) vs generated MAE; best image-token-mean MAE;
style probe vs generated accuracy; held-out steering antisymmetric effect A (year, style) at |alpha|=0.3 and the largest
|A| among orthogonal controls; removal (3 layers, last token + generated): year r and MAE before -> after, style acc.
Output: results/rev1/scale_internal.csv, paper/tables/r1_scale.tex"""
from pathlib import Path
import numpy as np, pandas as pd, json
ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'paper' / 'figures').mkdir(parents=True, exist_ok=True); (ROOT / 'paper' / 'tables').mkdir(parents=True, exist_ok=True); R = ROOT / 'results' / 'rev1'
M = [('Qwen3-VL-2B-Instruct', 'Qwen3-VL-2B', 19), ('Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B', 24), ('Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B', 43),
     ('InternVL3-8B-hf', 'InternVL3-8B', 21)]
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
rows, L = [], []
for tag, disp, lay in M:
    pp = ROOT / 'results' / f'probe__{tag}.csv'
    if not pp.exists(): continue
    p = pd.read_csv(pp); nL = p.layer.max()
    q = p[p.pos == 'last']; b = q.loc[q.year_mae.idxmin()]; qi = p[p.pos == 'img']; bi = qi.loc[qi.year_mae.idxmin()]
    s = json.load(open(ROOT / 'results' / f'eval__{tag}__full.json'))
    r = dict(model=disp, layers=nL, best_layer=int(b.layer), rel=b.layer / nL, probe_mae=b.year_mae, gen_mae=s['year_mae'],
             img_mae=bi.year_mae, style_probe=q.style_acc.max(), style_gen=s['style_acc'], steer_layer=lay)
    rd = R / f'random_dist__{tag}.csv'
    if rd.exists():
        d = pd.read_csv(rd)
        for task in ['year', 'style']:
            r[f'A_{task}'] = d[(d.task == task) & (d.dir == 'global')].A.iloc[0]
            r[f'Actrl_{task}'] = d[(d.task == task) & (d.family.isin(['randorth', 'rand', 'pc2orth']))].A.abs().max()
    f6 = ROOT / 'results' / 'intervene' / f'{tag}__D6c.jsonl'
    if f6.exists():
        dd = pd.concat([pd.read_json(ROOT / 'results' / 'intervene' / f'{tag}__{x}.jsonl', lines=True) for x in ['D6', 'D6c']]).drop_duplicates(['spec', 'file'], keep='last')
        def met(sp):
            gy = dd[dd.spec == f'{sp}|year'].set_index('file'); gs = dd[dd.spec == f'{sp}|style'].set_index('file')
            pr = pd.to_numeric(gy.pred, errors='coerce'); y = ev.year.reindex(gy.index)
            return np.corrcoef(pr.fillna(pr.median()), y)[0, 1], (pr - y).abs().mean(), (gs.pred.values == ev['style'].reindex(gs.index).values).mean()
        r['r0'], r['mae0'], r['acc0'] = met('none'); r['r1'], r['mae1'], r['acc1'] = met('remove|global|multi|1.0|lastgen')
        ctl = [met(f'remove|randorth{k}|multi|1.0|lastgen') for k in range(5)]
        r['mae_ctl_max'] = max(c[1] for c in ctl); r['acc_ctl_min'] = min(c[2] for c in ctl)
    rows.append(r)
    g = lambda k, f='{:.1f}': (f.format(r[k]) if k in r and pd.notna(r[k]) else '--')
    L.append(f"{disp} & {nL} & {int(b.layer)} ({b.layer/nL:.2f}) & {g('probe_mae')} / {g('gen_mae')} & {g('img_mae')} & "
             f"{g('style_probe','{:.3f}')} / {g('style_gen','{:.3f}')} & {lay} & {g('A_year','{:.0f}')} ({g('Actrl_year','{:.0f}')}) & "
             f"{g('A_style','{:.0f}')} ({g('Actrl_style','{:.0f}')}) & {g('r0','{:.2f}')}$\\to${g('r1','{:.2f}')} & {g('mae0')}$\\to${g('mae1')} ({g('mae_ctl_max')}) & "
             f"{g('acc0','{:.3f}')}$\\to${g('acc1','{:.3f}')} \\\\")
pd.DataFrame(rows).to_csv(R / 'scale_internal.csv', index=False)
(ROOT / 'paper' / 'tables' / 'r1_scale.tex').write_text('\n'.join(L).replace('0.', '.') if False else '\n'.join(L))
print(pd.DataFrame(rows).round(3).to_string())
