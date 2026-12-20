"""Hierarchy-aware re-check of the main findings for every finished model.

Families group WikiArt styles whose labels are nested or near-synonymous (documented in docs/DATA.md).
Outputs results/hierarchy_full.csv:
  style_acc, family_acc, partial (1 exact / 0.5 same family),
  year MAE of the model's own answer vs. MAE implied by its predicted style (median year of that style),
  year MAE split by style outcome (exact / family-only / family-wrong).
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    'Renaissance': ['Early_Renaissance', 'High_Renaissance', 'Northern_Renaissance', 'Mannerism_Late_Renaissance'],
    'Cubism': ['Cubism', 'Analytical_Cubism', 'Synthetic_Cubism'],
    'Realism': ['Realism', 'Contemporary_Realism', 'New_Realism'],
    'AbstractExpr': ['Abstract_Expressionism', 'Action_painting', 'Color_Field_Painting'],
    'Impressionism': ['Impressionism', 'Post_Impressionism', 'Pointillism'],
}
FAM = {s: f for f, ss in FAMILIES.items() for s in ss}
fam = lambda s: FAM.get(s, s)

def load(mtag, task):
    p = ROOT / 'results' / 'raw' / f'{mtag}__{task}__full.jsonl'
    return pd.DataFrame([json.loads(l) for l in p.open()]) if p.exists() else None

def main():
    gt = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
    tags = sorted({p.name.split('__')[0] for p in (ROOT / 'results' / 'raw').glob('*__style__full.jsonl')})
    rows = []
    for m in tags:
        s, y = load(m, 'style'), load(m, 'year')
        if s is None or y is None or len(s) < len(gt) or len(y) < len(gt):
            continue
        j = gt.merge(s[['file', 'pred']].rename(columns={'pred': 'ps'}), on='file') \
              .merge(y[['file', 'pred']].rename(columns={'pred': 'py'}), on='file')
        exact = j.ps == j['style']
        famok = j.ps.map(fam) == j['style'].map(fam)
        e = (j.py - j.year).abs()
        e_style = (j.ps.map(st['median']) - j.year).abs()
        r = dict(model=m, n=len(j),
                 style_acc=exact.mean(), family_acc=famok.mean(), partial=(exact + 0.5 * (famok & ~exact)).mean(),
                 year_mae=e.mean(), style_implied_mae=e_style.mean(),
                 oracle_true_style_mae=(j['style'].map(st['median']) - j.year).abs().mean(),
                 mae_exact=e[exact].mean(), mae_family_only=e[famok & ~exact].mean(), mae_family_wrong=e[~famok].mean(),
                 frac_family_wrong=(~famok).mean(),
                 # among family-correct answers only: is the year still better than what the predicted style implies?
                 year_mae_famok=e[famok].mean(), style_implied_mae_famok=e_style[famok].mean())
        rows.append(r)
    df = pd.DataFrame(rows).round(3)
    df.to_csv(ROOT / 'results' / 'hierarchy_full.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))

if __name__ == '__main__':
    main()
