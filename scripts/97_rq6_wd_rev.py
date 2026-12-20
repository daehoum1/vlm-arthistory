"""Revision 1 (R2.7, R2.10): fixed-hyperparameter transfer of temporal re-ranking to Wikidata paintings.
lam, h fixed to the medians of the NESTED WikiArt selections (results/rev1/rq6rev__<tag>.json: fixed_for_transfer);
KDE from all dated WikiArt images. Subsets: all mapped paintings; paintings whose artist is not in WikiArt (name match).
Statistics: exact McNemar and artist-cluster bootstrap (Wikidata creator QID); shuffled own year (20 seeds, fixed lam/h).
Output: results/rev1/rq6wd_rev__<tag>.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
from common import parse_style
R = import_module('96_rq6_rev')
ROOT = Path(__file__).resolve().parents[1]

def main(tag):
    rng = np.random.default_rng(0)
    fx = json.load(open(ROOT / 'results' / 'rev1' / f'rq6rev__{tag}.json'))['fixed_for_transfer']
    lam, h = fx['lam'], fx['h']
    z = np.load(ROOT / 'results' / 'scores' / f'{tag}__wd_sample.npz', allow_pickle=True)
    keys = z['keys']; kidx = {k: i for i, k in enumerate(keys)}
    lp = z['logp'] - np.logaddexp.reduce(z['logp'], 1, keepdims=True)
    wd = pd.read_csv(ROOT / 'data' / 'wd_sample.csv').set_index('file').loc[z['files']]
    lab = np.array([s if how == 'exact' else None for s, how in (parse_style(str(m)) for m in wd.movement)], dtype=object)
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet'); meta = meta[meta.year.notna()]
    T = R.logdens_table({k: meta.year[meta['style'] == k].values.astype(float) for k in keys}, keys, h)
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__wd_sample.jsonl', lines=True).set_index('file').pred.reindex(wd.index).values.astype(float)
    gen = np.where(np.isnan(gen), np.nanmedian(gen), gen)
    sig = np.load(ROOT / 'results' / 'enc' / 'wd_siglip_pred.npz', allow_pickle=True)
    sigy = pd.Series(sig['knn'], index=sig['files']).reindex(wd.index).values
    res = {'lam': lam, 'h': h}
    for sub, mask in [('all mapped', np.array([l is not None for l in lab])),
                      ('mapped, artist not in WikiArt', np.array([l is not None for l in lab]) & ~wd.artist_in_wikiart.values)]:
        k = mask; true = np.array([kidx[l] for l in lab[k]]); g = wd.artist_qid.values[k]; base = lp[k].argmax(1)
        r = {'n': int(k.sum()), 'n_artists': int(len(np.unique(g))), 'base_acc': float((base == true).mean())}
        for nm, y in [('own year', gen), ('SigLIP kNN year', sigy), ('Wikidata year (oracle reference)', wd.year.values.astype(float))]:
            p = (lp[k] + lam * R.look(T, y[k])).argmax(1)
            r[nm] = dict(acc=float((p == true).mean()), **R.paired_stats(p, base, true, g, rng))
        accs = [float(((lp[k] + lam * R.look(T, np.random.default_rng(100 + s).permutation(gen)[k])).argmax(1) == true).mean()) for s in range(20)]
        r['shuffled own year (20 seeds)'] = dict(acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs)))
        res[sub] = r
    json.dump(res, open(ROOT / 'results' / 'rev1' / f'rq6wd_rev__{tag}.json', 'w'), indent=1)
    for sub in ['all mapped', 'mapped, artist not in WikiArt']:
        r = res[sub]; print(tag, sub, r['n'], r['n_artists'], 'base', round(r['base_acc'], 3))
        for nm in ['own year', 'SigLIP kNN year', 'Wikidata year (oracle reference)']:
            x = r[nm]; print('  ', nm, round(x['acc'], 3), round(100 * x['delta'], 1), [round(100 * c, 1) for c in x['ci']], 'mcn', round(x['mcnemar_p'], 4), 'boot p', round(x['p_boot'], 4))
        print('   shuffled', r['shuffled own year (20 seeds)'])

if __name__ == '__main__':
    main(sys.argv[1])
