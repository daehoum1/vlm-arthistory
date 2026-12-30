"""Unit tests that need no GPU: parsers, samples, bootstrap estimators, direction properties, configuration consistency."""
import sys, yaml, numpy as np, pandas as pd
from pathlib import Path
from importlib import import_module
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / 'scripts'))
from tcommon import *; S = import_module('10_stats')
def test_config_matches_code():
    c = yaml.safe_load(open(R / 'config/experiments_v2.yaml'))
    for grp in c['models'].values():
        for h, m in grp.items():
            t = MODELS[h.split('/')[-1]]; assert (t[0], t[1], t[2], t[3]) == (h, m['n_layers'], m['remove_layers'], m['mid'])
    assert (c['format_control']['thresholds']['primary'], c['format_control']['thresholds']['secondary']) == (T1, T2)
    y = pd.read_csv(P / 'data/eval_sample.csv').year; assert int(y.median()) == T1 and int(y.quantile(.25)) == T2
def test_parsers():
    assert parse(f'ab{T1}', 'A')[0] == 1 and parse(f'ba{T1}', 'A')[0] == 0 and parse(f'ab{T1}', 'B.')[0] == 0 and parse(f'ab{T1}', 'Paint')[0] is None
    assert parse('copy', 'The number is 1764.')[0] == 1764 and parse('year', '1880s')[0] == 1885 and parse('copy', '176')[0] is None
def test_samples():
    w = wikidata(); assert w.common.sum() == 1018 and (w.common & w.strict).sum() == 934 and w.name_disjoint.sum() == 2461 and w.mapped.sum() == 1718 and w.file.is_unique
    assert w[w.common].cluster.nunique() == 514 and wikiart().file.is_unique and len(wikiart()) == 1071
def test_held_out_sample():                             # v10: disjoint from the main sample, no style label
    d = wikidata(); assert d.held.sum() == 1443 and not (d.held & d.common).any() and not d[d.held].mapped.any() and (d.held | d.common).sum() == d.name_disjoint.sum()

def test_bootstrap_pairing_and_corr():
    d, W, g, n = S.sample('wd', 'common'); assert W.shape == (2000, 1018) and n == 514
    x = np.random.default_rng(1).normal(size=1018); a = S.mean(x, W) - S.mean(x, W); assert a.x == 0 and np.allclose(a.b, 0)
    rep = np.repeat(np.arange(1018), W[0].astype(int)); assert np.isclose(S.mean(x, W).b[0], x[rep].mean(), atol=1e-6)
    y = d.year.values.astype(float); p = y + 50 * x; ok = np.ones(1018, bool); c = S.corr(p, y, W, ok)
    assert np.isclose(c.x, np.corrcoef(p, y)[0, 1], atol=1e-6) and np.isclose(c.b[0], np.corrcoef(p[rep], y[rep])[0, 1], atol=1e-4)
def test_holm():
    assert np.allclose(S.holm([.01, .04, .03]), [.03, .06, .06])
def test_direction_guarantee():
    r = np.random.default_rng(0); H = r.normal(size=(400, 30)) @ r.normal(size=(30, 30)); y = H @ r.normal(size=30) + r.normal(size=400); mu = H.mean(0); c = (y - y.mean()) @ (H - mu); u = c / np.linalg.norm(c)
    Hr = H - np.outer((H - mu) @ u, u); assert np.abs((y - y.mean()) @ (Hr - Hr.mean(0))).max() < 1e-8 * np.abs(c).max() * 400
    b = np.linalg.lstsq(np.c_[np.ones(400), Hr], y, rcond=None)[0]; assert np.allclose(np.c_[np.ones(400), Hr] @ b, y.mean(), atol=1e-6)
def test_saved_directions():
    for t in MODELS:
        f = T / 'results/directions' / f'{t}.npz'
        if not f.exists(): continue
        D = np.load(f, allow_pickle=True)
        for L in MODELS[t][2]:
            for k in ('0', 'ext'):
                u = D[f'time|{k}|{L}']; assert abs(np.linalg.norm(u) - 1) < 1e-5
                for n in ['pc2orth'] + [f'randorth{i}' for i in range(5)]: assert abs(u @ D[f'{n}|{k}|{L}']) < 1e-4
                Pm = D[f'period|{k}|{L}']; assert np.allclose(Pm @ Pm.T, np.eye(len(Pm)), atol=1e-4)
        ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file').loc[D['files']]; assert all(len(set(ev.artist_slug[D['fold'] == f]) & set(ev.artist_slug[D['fold'] != f])) == 0 for f in range(5))
