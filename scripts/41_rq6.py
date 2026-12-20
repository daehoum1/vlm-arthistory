"""RQ6: temporal-consistency reweighting of style predictions.

score(s | x) = log p_model(s | x) + lam * log p(yhat | s)
  p_model : softmax over the 27 teacher-forced option log-probs (results/scores/<tag>.npz)
  yhat    : the model's OWN generated year (no labels needed at inference), or an OOF probe year
  p(y|s)  : style-conditional year density, Gaussian KDE (bandwidth h, also absorbs year-estimation error),
            built per outer fold from dated WikiArt images that are not in the eval sample and whose artist is
            not in the test fold (artist-disjoint reference)
lam and h are chosen on 4 artist-disjoint folds and applied to the 5th (nested, no test leakage).
Controls: shuffled yhat (same marginal, no per-image info) and oracle (true year) as an upper bound.
Output: results/rq6__<tag>.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
H = import_module('22_hierarchy')
ROOT = Path(__file__).resolve().parents[1]
LAMS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12]
HS = [5, 10, 15, 25, 40]

def style_year_logdens(keys, yhat, ref, h):
    """log p(yhat | s) for every style, Gaussian KDE over reference years (vectorised on a 1-year grid)."""
    grid = np.arange(1150, 2051)
    out = np.zeros((len(yhat), len(keys)))
    yi = np.clip(np.round(yhat).astype(int), grid[0], grid[-1]) - grid[0]
    for j, k in enumerate(keys):
        ys = ref[k]
        d = np.exp(-0.5 * ((grid[:, None] - ys[None, :]) / h)**2).sum(1)
        d = d / d.sum() + 1e-6  # floor: never fully forbid a style
        out[:, j] = np.log(d / d.sum())[yi]
    return out

def evaluate(pred, true, keys):
    fam = np.vectorize(H.fam)
    acc = (pred == true).mean()
    bacc = np.mean([(pred[true == k] == k).mean() for k in np.unique(true)])
    facc = (fam(keys[pred]) == fam(keys[true])).mean()
    return dict(acc=acc, bacc=bacc, family_acc=facc)

def main(mtag, year_source='gen'):
    z = np.load(ROOT / 'results' / 'scores' / f'{mtag}.npz', allow_pickle=True)
    keys = z['keys']; kidx = {k: i for i, k in enumerate(keys)}
    lp = z['logp']; lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    true = ev['style'].map(kidx).values; groups = ev.artist_slug.values; ytrue = ev.year.values.astype(float)
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    pool = meta[meta.year.notna() & ~meta.file.isin(set(ev.index))]
    gen = pd.read_json(ROOT / 'results' / 'raw' / f'{mtag}__year__full.jsonl', lines=True).set_index('file').loc[z['files'], 'pred'].values.astype(float)
    gen = np.where(np.isnan(gen), np.nanmedian(gen), gen)
    rng = np.random.default_rng(0)
    oof = np.load(ROOT / 'results' / 'enc' / 'oof_siglip_so400m.npz', allow_pickle=True)
    sig = pd.Series(oof['kNN-20'], index=oof['files']).loc[z['files']].values
    sources = {'generated': gen, 'SigLIP kNN year (supervised, external)': sig, 'shuffled (control)': rng.permutation(gen), 'oracle true year': ytrue}
    res = {'base': evaluate(lp.argmax(1), true, keys), 'n': len(true)}
    folds = list(GroupKFold(5).split(lp, true, groups))
    fold_dens = []
    for tr, te in folds:
        rd = pool[~pool.artist_slug.isin(set(groups[te]))]
        ref = {k: rd.year[rd['style'] == k].values.astype(float) for k in keys}
        fold_dens.append({(s, h): style_year_logdens(keys, y, ref, h) for s, y in sources.items() for h in HS})
    for s in sources:
        pred = np.zeros(len(true), int); chosen = []
        for (tr, te), dens in zip(folds, fold_dens):
            best = max(((l, h) for l in LAMS for h in HS),
                       key=lambda lh: ((lp[tr] + lh[0] * dens[(s, lh[1])][tr]).argmax(1) == true[tr]).mean())
            chosen.append(best)
            pred[te] = (lp[te] + best[0] * dens[(s, best[1])][te]).argmax(1)
        r = evaluate(pred, true, keys); r['chosen_lam_h'] = chosen
        # where does the gain come from? split by base-prediction family correctness
        b = lp.argmax(1); fam = np.vectorize(H.fam)
        fam_ok = fam(keys[b]) == fam(keys[true])
        r['delta_acc_base_family_ok'] = (pred[fam_ok] == true[fam_ok]).mean() - (b[fam_ok] == true[fam_ok]).mean()
        r['delta_acc_base_family_wrong'] = (pred[~fam_ok] == true[~fam_ok]).mean() - (b[~fam_ok] == true[~fam_ok]).mean()
        r['share_family_wrong'] = (~fam_ok).mean()
        r['changed'] = (pred != b).mean(); r['fixed'] = ((pred == true) & (b != true)).mean(); r['broken'] = ((pred != true) & (b == true)).mean()
        # paired statistics vs base: exact McNemar and artist-cluster bootstrap CI of the accuracy gain
        from scipy.stats import binomtest
        n01, n10 = int(((pred == true) & (b != true)).sum()), int(((pred != true) & (b == true)).sum())
        r['mcnemar_p'] = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
        d = (pred == true).astype(float) - (b == true).astype(float)
        bs = []
        for _ in range(2000):
            idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
            bs.append(d[idx].mean())
        r['delta_acc'] = d.mean(); r['delta_acc_ci95'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res[s] = r
    out = ROOT / 'results' / f'rq6__{mtag}.json'
    json.dump(res, open(out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))

if __name__ == '__main__':
    main(sys.argv[1])
