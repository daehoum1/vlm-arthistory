"""Prompt/option-order robustness on the full WikiArt eval sample.
For each variant: year MAE / within10 (year) or accuracy / balanced accuracy / wrong-style temporal distance
(style), plus agreement with the base prompt's answer.
Output: results/robust_prompt.csv
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)['median']
rows = []
for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
    for task in ['year', 'style']:
        base = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__{task}__full.jsonl', lines=True).set_index('file').pred.reindex(ev.index)
        for f in [ROOT / 'results' / 'raw' / f'{tag}__{task}__full.jsonl'] + sorted(map(Path, glob.glob(str(ROOT / 'results' / 'raw' / f'{tag}__{task}__full_*.jsonl')))):
            v = f.stem.split('__')[-1].replace('full', 'base').replace('base_', '')
            p = pd.read_json(f, lines=True).set_index('file').pred.reindex(ev.index)
            r = dict(model=tag, task=task, variant=v, n=int(p.notna().sum()), parse_fail=float(p.isna().mean()))
            if task == 'year':
                e = (p - ev.year).abs()
                r.update(mae=e.mean(), within10=(e <= 10).mean(), agree_base_within5=((p - base).abs() <= 5).mean())
            else:
                ok = p == ev['style']
                r.update(acc=ok.mean(), bacc=ok.groupby(ev['style']).mean().mean(), agree_base=(p == base).mean(),
                         err_time_dist=np.nanmedian((p[~ok & p.notna()].map(st) - ev['style'][~ok & p.notna()].map(st)).abs()))
            rows.append(r)
out = pd.DataFrame(rows).round(3); out.to_csv(ROOT / 'results' / 'robust_prompt.csv', index=False); print(out.to_string())
