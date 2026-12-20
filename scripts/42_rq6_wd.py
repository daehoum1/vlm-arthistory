"""RQ6 transfer to the Wikidata/Commons sample, with NO re-tuning.
lam,h = the per-model median of the values chosen on WikiArt (results/rq6__<tag>.json, 'generated');
style-year density from ALL dated WikiArt images (disjoint source). Evaluated on wd images whose movement maps
exactly to one of the 27 classes. Controls: shuffled own year, oracle Wikidata year.
Output: results/rq6_wd__<tag>.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
from common import parse_style
R6 = import_module('41_rq6')
ROOT = Path(__file__).resolve().parents[1]

def main(tag):
    z = np.load(ROOT / 'results' / 'scores' / f'{tag}__wd_sample.npz', allow_pickle=True)
    keys = z['keys']; kidx = {k: i for i, k in enumerate(keys)}
    lp = z['logp']; lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
    wd = pd.read_csv(ROOT / 'data' / 'wd_sample.csv').set_index('file').loc[z['files']]
    lab = np.array([s if how == 'exact' else None for s, how in (parse_style(str(m)) for m in wd.movement)], dtype=object)
    k = np.array([l is not None for l in lab])
    true = np.array([kidx[l] for l in lab[k]])
    chosen = json.load(open(ROOT / 'results' / f'rq6__{tag}.json'))['generated']['chosen_lam_h']
    lam, h = float(np.median([c[0] for c in chosen])), float(np.median([c[1] for c in chosen]))
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet'); meta = meta[meta.year.notna()]
    ref = {s: meta.year[meta['style'] == s].values.astype(float) for s in keys}
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__wd_sample.jsonl', lines=True).set_index('file').pred.reindex(wd.index).values.astype(float)
    gen = np.where(np.isnan(gen), np.nanmedian(gen), gen)
    sig = np.load(ROOT / 'results' / 'enc' / 'wd_siglip_pred.npz', allow_pickle=True)
    sigy = pd.Series(sig['knn'], index=sig['files']).reindex(wd.index).values
    rng = np.random.default_rng(0)
    srcs = {'generated': gen, 'SigLIP kNN year (WikiArt-trained)': sigy, 'shuffled (control)': rng.permutation(gen),
            'oracle Wikidata year': wd.year.values.astype(float)}
    b = lp[k].argmax(1)
    res = {'n_mapped': int(k.sum()), 'lam': lam, 'h': h, 'base_acc': float((b == true).mean())}
    for s, y in srcs.items():
        d = R6.style_year_logdens(keys, y[k], ref, h)
        p = (lp[k] + lam * d).argmax(1)
        n01, n10 = int(((p == true) & (b != true)).sum()), int(((p != true) & (b == true)).sum())
        res[s] = dict(acc=float((p == true).mean()), delta=float((p == true).mean() - (b == true).mean()),
                      fixed=n01, broken=n10, mcnemar_p=float(binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0)
    json.dump(res, open(ROOT / 'results' / f'rq6_wd__{tag}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main(sys.argv[1])
