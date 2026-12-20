"""Revision 1 (R2.3): outlier-inclusive and hard-subset evaluation.
(a) The 844 style outliers excluded from the sample (year outside the style's P1-P99): year MAE, style accuracy,
    temporal error distance, compared with the filtered sample (greedy answers, same prompts).
(b) Within the filtered sample: early/late tail (lowest/highest 15% within the style's P1-P99 range), chronologically
    atypical paintings (|year - style median| > style IQR), multi-label files: year MAE, style acc, re-ranking gain.
Output: results/rev1/hard_subsets.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy'); fam = np.vectorize(H.fam)
ROOT = Path(__file__).resolve().parents[1]
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
base = meta.file.str.split('/').str[1]; multi = set(base[base.duplicated(keep=False)])

def stats(name, sub, df, ps, py, extra=None):
    ok = py.notna()
    t = df['style'].values; p = ps.values; wrong = pd.notna(p) & (p != t)
    r = dict(model=name, subset=sub, n=len(df), n_artists=df.artist_slug.nunique(), year_mae=float((py[ok] - df.year[ok]).abs().mean()),
             style_acc=float((p == t).mean()), family_acc=float((fam(np.where(pd.notna(p), p, 'x')) == fam(t)).mean()),
             err_dist=float(np.median(np.abs(st['median'].reindex(p[wrong]).values - st['median'].reindex(t[wrong]).values))) if wrong.any() else np.nan)
    if extra: r.update(extra)
    return r

def main():
    rows = []
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
    q = (ev.year - ev['style'].map(st.p01)) / (ev['style'].map(st.p99) - ev['style'].map(st.p01))
    atyp = (ev.year - ev['style'].map(st['median'])).abs() > (ev['style'].map(st.p75) - ev['style'].map(st.p25))
    SUBS = {'all (filtered sample)': np.ones(len(ev), bool), 'early tail': (q < 0.15).values, 'late tail': (q > 0.85).values,
            'atypical (|y - median| > IQR)': atyp.values, 'multi-label file': ev.index.str.split('/').str[1].isin(multi)}
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        ld = lambda task, sample='full', idx=ev.index: pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__{task}__{sample}.jsonl', lines=True).drop_duplicates('file', keep='last').set_index('file').pred.reindex(idx)
        ps, py = ld('style'), ld('year').astype(float)
        rr = ROOT / 'results' / 'rev1' / f'rq6rev_preds__{tag}.csv'
        rp = pd.read_csv(rr, index_col=0) if rr.exists() else None
        for sn, m in SUBS.items():
            extra = None
            if rp is not None:
                b = rp['A greedy-equivalent option argmax'].values[m]; k = rp['I KDE re-ranking, own year (nested)'].values[m]; tr = rp['true'].values[m]
                extra = dict(rerank_gain=float((k == tr).mean() - (b == tr).mean()))
            rows.append(stats(tag, sn, ev[m], ps[m], py[m], extra))
        op = ROOT / 'results' / 'raw' / f'{tag}__year__outliers.jsonl'
        if op.exists():
            ou = pd.read_csv(ROOT / 'data' / 'outliers.csv').set_index('file')
            rows.append(stats(tag, 'excluded style outliers', ou, ld('style', 'outliers', ou.index), ld('year', 'outliers', ou.index).astype(float)))
            ou_q = ou.year < ou['style'].map(st.p01)
            rows.append(stats(tag, 'excluded outliers, earlier than P1', ou[ou_q], ld('style', 'outliers', ou.index)[ou_q.values], ld('year', 'outliers', ou.index).astype(float)[ou_q.values]))
            rows.append(stats(tag, 'excluded outliers, later than P99', ou[~ou_q], ld('style', 'outliers', ou.index)[~ou_q.values], ld('year', 'outliers', ou.index).astype(float)[~ou_q.values]))
    out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'rev1' / 'hard_subsets.csv', index=False); print(out.round(3).to_string())

if __name__ == '__main__':
    main()
