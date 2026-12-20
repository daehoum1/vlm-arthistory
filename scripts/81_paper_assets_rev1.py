"""Revision-1 tables (paper/tables/r1_*.tex) from results/rev1 (single source of truth for revised numbers)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / 'results' / 'rev1', ROOT / 'paper' / 'tables'
for _d in (T, ROOT / 'paper' / 'figures'): _d.mkdir(parents=True, exist_ok=True)
import importlib.util, sys
spec = importlib.util.spec_from_file_location('a80', ROOT / 'scripts' / '80_paper_assets.py')
MODELS = [('Qwen3-VL-2B-Instruct', 'Qwen3-VL-2B'), ('Qwen3-VL-4B-Instruct', 'Qwen3-VL-4B'), ('Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B'),
          ('Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B'), ('Qwen2.5-VL-3B-Instruct', 'Qwen2.5-VL-3B'), ('Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-7B'),
          ('Qwen2.5-VL-32B-Instruct', 'Qwen2.5-VL-32B'), ('InternVL3-2B-hf', 'InternVL3-2B'), ('InternVL3-8B-hf', 'InternVL3-8B'),
          ('InternVL3-14B-hf', 'InternVL3-14B'), ('InternVL3-38B-hf', 'InternVL3-38B'), ('llava-1.5-7b-hf', 'LLaVA-1.5-7B'),
          ('llava-onevision-qwen2-7b-ov-hf', 'LLaVA-OV-7B')]
NEW = [(t, d) for t, d in [('Qwen3.5-9B', 'Qwen3.5-9B'), ('InternVL3_5-8B-HF', 'InternVL3.5-8B')]
       if (ROOT / 'results' / 'raw' / f'{t}__style__full.jsonl').exists()]
MODELS = MODELS + NEW
D = dict(MODELS)
f3 = lambda x: (f'{x:.3f}'.replace('0.', '.', 1) if abs(x) < 1 else f'{x:.3f}')
f1 = lambda x: f'{x:.1f}'
def w(name, body): (T / f'{name}.tex').write_text(body); print('table', name)
SEP = {'Qwen3-VL-32B-Instruct', 'Qwen2.5-VL-32B-Instruct', 'InternVL3-38B-hf', 'llava-onevision-qwen2-7b-ov-hf'}

def main_table():
    s = pd.read_csv(ROOT / 'results' / 'summary_full.csv').set_index('model'); h = pd.read_csv(ROOT / 'results' / 'hierarchy_full.csv').set_index('model')
    dt = pd.read_csv(R / 'dating_all.csv').set_index('model'); er = pd.read_csv(R / 'errors_all.csv').set_index('model')
    L = []
    for tag, d in MODELS:
        if not all(tag in x.index for x in (s, h, dt, er)): continue
        r, q, a, e = s.loc[tag], h.loc[tag], dt.loc[tag], er.loc[tag]
        L.append(f"{d} & {f3(r.style_acc)} & {f3(r.style_bacc)} & {f3(q.family_acc)} & {f1(a.mae_micro)} [{f1(a.mae_lo)}, {f1(a.mae_hi)}] & "
                 f"{f1(a.mae_century_macro)} & {a.medae:.0f} & {f3(a.within10)} & {f3(a.century_acc)} \\\\")
        if tag in SEP: L.append('\\midrule')
    L.append('\\midrule')
    for name in ['SigLIP kNN-20', 'CLIP kNN-20']:
        a = dt.loc[name]
        L.append(f"{name} (supervised) & -- & -- & -- & {f1(a.mae_micro)} [{f1(a.mae_lo)}, {f1(a.mae_hi)}] & {f1(a.mae_century_macro)} & {a.medae:.0f} & {f3(a.within10)} & {f3(a.century_acc)} \\\\")
    w('r1_main', '\n'.join(L))

def errors_table():
    er = pd.read_csv(R / 'errors_all.csv').set_index('model'); ec = pd.read_csv(R / 'errors_clip.csv').set_index('model')
    L = []
    for tag, d in MODELS:
        if tag not in er.index: continue
        e = er.loc[tag]
        L.append(f"{d} & {int(e.n_wrong):,} & {e.median_d:.0f} [{e.median_d_lo:.0f}, {e.median_d_hi:.0f}] & {e.uniform_median:.0f} & {e.freq_median:.0f} & {e.perm_median:.0f} & "
                 f"{100*e.share_cross_family:.0f} & {e.median_d_crossfam:.0f} / {e.perm_median_crossfam:.0f} \\\\")
        if tag in SEP: L.append('\\midrule')
    L.append('\\midrule')
    N = {'siglip_so400m_zeroshot': 'SigLIP zero-shot', 'clip_l14_zeroshot': 'CLIP zero-shot',
         'siglip_so400m_supervised': 'SigLIP logistic (supervised)', 'clip_l14_supervised': 'CLIP logistic (supervised)'}
    for k, d in N.items():
        e = ec.loc[k]
        L.append(f"{d} (acc.\\ {f3(e.acc)}) & {int(e.n_wrong):,} & {e.median_d:.0f} [{e.median_d_lo:.0f}, {e.median_d_hi:.0f}] & {e.uniform_median:.0f} & {e.freq_median:.0f} & {e.perm_median:.0f} & "
                 f"{100*e.share_cross_family:.0f} & {e.median_d_crossfam:.0f} / {e.perm_median_crossfam:.0f} \\\\")
    w('r1_errors', '\n'.join(L))

def rq3_table():
    L = []
    P = ['direct year', 'mixture median', 'mixture mean', 'pred-style median', 'true-style median (oracle)', 'SigLIP kNN', 'global median']
    NM = {'direct year': 'Generated year', 'mixture median': 'Style-distribution median', 'mixture mean': 'Style-distribution mean',
          'pred-style median': 'Predicted-style median', 'true-style median (oracle)': 'True-style median (oracle)',
          'SigLIP kNN': 'SigLIP $k$-NN (supervised)', 'global median': 'Global median'}
    S = ['all', 'family correct', 'family wrong', 'early tail (lowest 15% within style range)', 'late tail (top 15%)']
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        m = pd.read_csv(R / f'rq3_mixture__{tag}.csv').pivot_table(index='predictor', columns='subset', values='mae')
        n = pd.read_csv(R / f'rq3_mixture__{tag}.csv').groupby('subset').n.max()
        for i, p in enumerate(P):
            L.append(f"{D[tag] if i == 0 else ''} & {NM[p]} & " + ' & '.join(f1(m.loc[p, c]) for c in S) + ' \\\\')
        L.append(f" & $n$ & " + ' & '.join(f'{n[c]:,}' for c in S) + ' \\\\')
        L.append('\\midrule')
    w('r1_rq3', '\n'.join(L[:-1]))

def consistency_table():
    c = pd.read_csv(R / 'consistency_all.csv').set_index('model')
    K = ['trueS_trueY', 'predS_predY', 'predS_trueY', 'trueS_predY', 'predS_shufY', 'randS_predY']
    L = [f"{d} & " + ' & '.join(f3(c.loc[t, f'iqr_{k}']) for k in K) + ' \\\\' for t, d in MODELS if t in c.index]
    w('r1_consistency', '\n'.join(L))

def stats_table():
    s = pd.read_csv(R / 'stats_dating.csv'); s = s[s.family == 'vs SigLIP kNN']
    L = []
    for tag, d in MODELS:
        if not (s.comparison == f'{tag} - SigLIP').any(): continue
        a = s[(s.comparison == f'{tag} - SigLIP') & (s.metric == 'mae')].iloc[0]; b = s[(s.comparison == f'{tag} - SigLIP') & (s.metric == 'cmacro')].iloc[0]
        pf = lambda p: '$<$.001' if p < 0.001 else f3(p)
        L.append(f"{d} & {a.est:+.1f} [{a.lo:+.1f}, {a.hi:+.1f}] & {pf(a.p_holm)} & {b.est:+.1f} [{b.lo:+.1f}, {b.hi:+.1f}] & {pf(b.p_holm)} \\\\")
    w('r1_stats_sig', '\n'.join(L))
    s = pd.read_csv(R / 'stats_dating.csv'); s = s[s.family == 'size step']
    L = []
    for comp, g in s.groupby('comparison', sort=False):
        a, b = comp.split(' - ')
        cells = []
        for mtr in ['mae', 'cmacro', 'acc']:
            r = g[g.metric == mtr].iloc[0]; k = 100 if mtr == 'acc' else 1
            cells.append(f"{k*r.est:+.1f} [{k*r.lo:+.1f}, {k*r.hi:+.1f}]")
        L.append(f"{D[a]} vs {D[b].split('-')[-1]} & " + ' & '.join(cells) + ' \\\\')
    w('r1_stats_size', '\n'.join(L))

if __name__ == '__main__':
    main_table(); errors_table(); rq3_table(); consistency_table(); stats_table()

def pf(p): return '$<$.001' if p < 0.001 else f'{p:.3f}'.replace('0.', '.', 1)

def rq6_table():
    ROWS = [('A greedy-equivalent option argmax', 'Option-score argmax (= greedy, 98\\%)', 'none', '27 scored options'),
            ('C length-normalised option argmax', 'Length-normalised option scores', 'none', '27 scored options'),
            ('I KDE re-ranking, own year (nested)', 'KDE re-ranking, own year', 'none (test); reference years', 'options + 1 generation'),
            ('H Gaussian re-ranking, own year (nested)', 'Gaussian re-ranking, own year', 'none (test); reference years', 'options + 1 generation'),
            ('E year-conditioned prompting (own year in prompt)', 'Own year in the style prompt', 'none', '2 generations'),
            ('F joint style+year prompt', 'Joint style-and-year prompt', 'none', '1 generation'),
            ('G prompt ensemble (4 prompts, majority vote)', 'Prompt ensemble (4 prompts)', 'none', '4 generations'),
            ('D year-only (train prior, h=15)', 'Year only (class prior)', 'reference years', '1 generation'),
            ('KDE re-ranking, SigLIP kNN year (nested)', 'KDE re-ranking, SigLIP $k$-NN year', 'dated training images', 'options + encoder'),
            ('K0 learned calibration without temporal term (LR on scores only)', 'Learned calibration, scores only', 'style labels (other artists)', 'options'),
            ('K learned calibration (LR on scores + temporal log-density; uses labels of other artists)', 'Learned calibration, scores + temporal term', 'style labels (other artists)', 'options + 1 generation'),
            ('J hidden-state style probe (supervised ridge, OOF)', 'Hidden-state style probe', 'style labels (other artists)', 'hidden states'),
            ('Oracle-year reference (nested)', 'Oracle-year reference', 'true year of test image', 'options')]
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        d = json.load(open(R / f'rq6rev__{tag}.json')); first = True
        for key, name, lab, extra in ROWS:
            if key not in d: continue
            r = d[key]
            delta = '--' if key.startswith('A ') else f"{100*r['delta']:+.1f} [{100*r['ci'][0]:+.1f}, {100*r['ci'][1]:+.1f}]"
            fw = '--' if key.startswith('A ') else f"{100*r['delta_family_wrong']:+.1f} / {100*r['delta_family_correct']:+.1f}"
            L.append(f"{D[tag] if first else ''} & {name} & {f3(r['acc'])} & {f3(r['bacc'])} & {delta} & {fw} & {'--' if key.startswith('A ') else pf(r['mcnemar_p'])} & {lab} & {extra} \\\\")
            first = False
        for key, name in [('global shuffle, re-tuned (nested)', 'Shuffled own year, re-tuned'), ('global shuffle, fixed lam/h', 'Shuffled own year, fixed $\\lambda,h$'),
                          ('within-family shuffle, fixed lam/h (offline diagnostic)', 'Within-family shuffle$^\\dagger$'),
                          ('within-style shuffle, fixed lam/h (offline diagnostic)', 'Within-style shuffle$^\\dagger$')]:
            r = d[key]
            L.append(f" & {name} & {f3(r['acc_mean'])} ($\\pm${r['acc_sd']:.3f}) & -- & {100*r['delta_mean']:+.1f} & -- & -- & -- & -- \\\\")
        L.append('\\midrule')
    w('r1_rq6', '\n'.join(L[:-1]))

def rq6_wd_table():
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        d = json.load(open(R / f'rq6wd_rev__{tag}.json'))
        for sub, nm in [('all mapped', 'All mapped'), ('mapped, artist not in WikiArt', 'Artist not in WikiArt')]:
            r = d[sub]
            cells = []
            for k in ['own year', 'SigLIP kNN year', 'Wikidata year (oracle reference)']:
                x = r[k]; cells.append(f"{100*x['delta']:+.1f} [{100*x['ci'][0]:+.1f}, {100*x['ci'][1]:+.1f}]")
            L.append(f"{D[tag] if sub == 'all mapped' else ''} & {nm} ({r['n']:,}; {r['n_artists']}) & {f3(r['base_acc'])} & " + ' & '.join(cells)
                     + f" & {100*(r['shuffled own year (20 seeds)']['acc_mean'] - r['base_acc']):+.1f} \\\\")
        L.append('\\midrule')
    w('r1_rq6_wd', '\n'.join(L[:-1]))

def probe_tables():
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        p = R / f'visual_probe__{tag}.csv'
        if not p.exists(): continue
        v = pd.read_csv(p)
        NM = {'vis_mean': 'Vision encoder, mean', 'vis_max': 'Vision encoder, max', 'vis_mean+max': 'Vision encoder, mean+max',
              'lm_img_mean': 'LM image tokens, mean', 'lm_img_max': 'LM image tokens, max', 'lm_img_std': 'LM image tokens, std',
              'lm_img_mean+std': 'LM image tokens, mean+std', 'last_token': 'LM last prompt token'}
        first = True
        for k, nm in NM.items():
            g = v[v.features == k]; b = g.loc[g.year_mae.idxmin()]
            L.append(f"{D[tag] if first else ''} & {nm} & {int(b.dim)} & {int(b.layer)} & {f1(b.year_mae)} & {f3(b.year_r2)} & {f3(g.resid_r2.max())} & {f3(g.style_acc.max())} \\\\"); first = False
        L.append('\\midrule')
    e = pd.read_csv(R / 'visual_probe__external.csv')
    for _, b in e.iterrows():
        nm = {'siglip_so400m': 'SigLIP SO400M image embedding', 'clip_l14': 'CLIP ViT-L/14 image embedding'}[b.features]
        L.append(f"Reference & {nm} & {int(b.dim)} & -- & {f1(b.year_mae)} & {f3(b.year_r2)} & {f3(b.resid_r2)} & {f3(b.style_acc)} \\\\")
    w('r1_visual', '\n'.join(L))
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        c = pd.read_csv(R / f'probe_checks__{tag}.csv').set_index('check').value
        L.append(f"{D[tag]} & {f1(c['year probe MAE'])} / {f1(c['generated MAE'])} & {f3(c['year probe R2'])} / {f3(c['generated R2'])} & "
                 f"{c['probe bias (mean signed error)']:+.1f} / {c['generated bias']:+.1f} & {f1(c['probe error SD'])} / {f1(c['generated error SD'])} & "
                 f"{f3(c['corr(probe error, generated error)'])} & {f1(c['MAE of avg(probe, generated)'])} & {f1(c['year probe permuted-label MAE (vs true y)'])} & {f3(c['style probe, permuted labels'])} \\\\")
    w('r1_probecheck', '\n'.join(L))

if __name__ == '__main__':
    rq6_table(); rq6_wd_table(); probe_tables()

LAYER = {'Qwen3-VL-8B-Instruct': 24, 'InternVL3-8B-hf': 21}
def _iv(tag, run):
    p = R / f'intervene__{tag}__{run}.csv'
    return pd.read_csv(p) if p.exists() else None

def rq5_tables():
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        d1 = _iv(tag, 'D1')
        if d1 is None: continue
        dg = pd.read_csv(ROOT / 'results' / 'directions' / f'{tag}_diag.csv')
        sd = dg[(dg.direction == 'global') & (dg.layer == LAYER[tag])].sd_train.mean()
        z = np.load(ROOT / 'results' / 'directions' / f'{tag}.npz', allow_pickle=True)
        nb = np.mean([float(z[f'nbar|{f}|{LAYER[tag]}']) for f in range(5)])
        first = True
        for a in [0.05, 0.1, 0.15, 0.3, 0.5]:
            cells = []
            for task in ['year', 'style']:
                for s in [-a, a]:
                    r = d1[(d1.task == task) & (d1.strength == s) & (d1['dir'] == 'global')].iloc[0]
                    cells.append(f"{r.mean_shift:+.0f} [{r.shift_lo:+.0f}, {r.shift_hi:+.0f}]")
            L.append(f"{D[tag] if first else ''} & $\\pm${a:g} ({a*nb/sd:.1f}) & " + ' & '.join(cells) + ' \\\\'); first = False
        L.append('\\midrule')
    w('r1_rq5_dose', '\n'.join(L[:-1]))
    # direction comparison: antisymmetric effect A at |alpha|=0.3 (year, style); controls summarised
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        d1, d3, d5 = _iv(tag, 'D1'), _iv(tag, 'D3'), _iv(tag, 'D5')
        rd = R / f'random_dist__{tag}.csv'
        if d1 is None or d3 is None or not rd.exists(): continue
        rd = pd.read_csv(rd)
        def A(df, dr, task, where=None):
            q = df[(df['dir'] == dr) & (df.task == task) & (df.pos == 'all')]
            if where is not None: q = q[q['where'] == where]
            p, m = q[q.strength == 0.3].mean_shift.iloc[0], q[q.strength == -0.3].mean_shift.iloc[0]
            return (p - m) / 2, (p + m) / 2
        rows = [('Time direction (global)', A(d1, 'global', 'year'), A(d1, 'global', 'style'))]
        for dr, nm in [('between', 'Between-style'), ('style_ctrl', 'Within-style$^\\dagger$'), ('style_rel', 'Style, orthogonal to time$^\\dagger$'),
                       ('shuf', 'Shuffled-year covariance'), ('shuf_ws', 'Within-style shuffled-year$^\\dagger$')]:
            rows.append((nm, A(d3, dr, 'year'), A(d3, dr, 'style')))
        first = True
        for nm, (ay, sy), (as_, ss) in rows:
            L.append(f"{D[tag] if first else ''} & {nm} & {ay:+.0f} & {sy:+.0f} & {as_:+.0f} & {ss:+.0f} \\\\"); first = False
        for fam, nm in [('rand', 'Gaussian random (20 / 10)'), ('randorth', 'High-variance orthogonal (20 / 10)'), ('pc2orth', 'Leading orthogonal PC')]:
            y = rd[(rd.task == 'year') & (rd.family == fam)]; s = rd[(rd.task == 'style') & (rd.family == fam)]
            if fam == 'pc2orth':
                L.append(f" & {nm} & {y.A.iloc[0]:+.0f} & {y.S.iloc[0]:+.0f} & {s.A.iloc[0]:+.0f} & {s.S.iloc[0]:+.0f} \\\\")
            else:
                L.append(f" & {nm}: mean (max $|A|$) & {y.A.mean():+.0f} ({y.A.abs().max():.0f}) & {y.S.mean():+.0f} & {s.A.mean():+.0f} ({s.A.abs().max():.0f}) & {s.S.mean():+.0f} \\\\")
        for l in sorted(d5['where'].unique()):
            q = d5[d5['where'] == l]
            ay = (q[(q.task == 'year') & (q.strength == 0.3)].mean_shift.iloc[0] - q[(q.task == 'year') & (q.strength == -0.3)].mean_shift.iloc[0]) / 2
            sy = (q[(q.task == 'year') & (q.strength == 0.3)].mean_shift.iloc[0] + q[(q.task == 'year') & (q.strength == -0.3)].mean_shift.iloc[0]) / 2
            a2 = (q[(q.task == 'style') & (q.strength == 0.3)].mean_shift.iloc[0] - q[(q.task == 'style') & (q.strength == -0.3)].mean_shift.iloc[0]) / 2
            s2 = (q[(q.task == 'style') & (q.strength == 0.3)].mean_shift.iloc[0] + q[(q.task == 'style') & (q.strength == -0.3)].mean_shift.iloc[0]) / 2
            L.append(f" & Time direction, layer {l[1:]} & {ay:+.0f} & {sy:+.0f} & {a2:+.0f} & {s2:+.0f} \\\\")
        L.append('\\midrule')
    w('r1_rq5_dirs', '\n'.join(L[:-1]))
    # removal (last token + generated positions)
    L = []
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv').set_index('file')
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        p6 = ROOT / 'results' / 'intervene' / f'{tag}__D6c.jsonl'
        if not p6.exists(): continue
        dd = pd.concat([pd.read_json(ROOT / 'results' / 'intervene' / f'{tag}__{r}.jsonl', lines=True) for r in ['D6', 'D6c']]).drop_duplicates(['spec', 'file'], keep='last')
        CONDS = [('none', 'No intervention'), ('remove|global|multi|1.0|lastgen', 'Time direction, 3 layers, $\\beta=1$'),
                 ('remove|global|multi|0.5|lastgen', 'Time direction, 3 layers, $\\beta=0.5$'),
                 (f'remove|global|L{LAYER[tag]}|1.0|lastgen', f'Time direction, layer {LAYER[tag]}, $\\beta=1$'),
                 ('remove|style_ctrl|multi|1.0|lastgen', 'Within-style direction$^\\dagger$'), ('remove|style_rel|multi|1.0|lastgen', 'Style direction$^\\dagger$'),
                 ('remove|shuf|multi|1.0|lastgen', 'Shuffled-year direction'), ('remove|pc2orth|multi|1.0|lastgen', 'Leading orthogonal PC')]
        first = True
        def met(spec_prefix):
            gy = dd[dd.spec == f'{spec_prefix}|year'].set_index('file'); gs = dd[dd.spec == f'{spec_prefix}|style'].set_index('file')
            p = pd.to_numeric(gy.pred, errors='coerce'); y = ev.year.reindex(gy.index)
            acc = (gs.pred.values == ev['style'].reindex(gs.index).values).mean()
            import importlib; H = importlib.import_module('22_hierarchy'); fm = np.vectorize(H.fam)
            facc = (fm(gs.pred.fillna('x').values) == fm(ev['style'].reindex(gs.index).values)).mean()
            return (p - y).abs().mean(), np.corrcoef(p.fillna(p.median()), y)[0, 1], acc, facc, p.isna().mean()
        sys.path.insert(0, str(ROOT / 'scripts'))
        for sp, nm in CONDS:
            m = met(sp); L.append(f"{D[tag] if first else ''} & {nm} & {f1(m[0])} & {f3(m[1])} & {f3(m[2])} & {f3(m[3])} \\\\"); first = False
        rs = [met(f'remove|randorth{k}|multi|1.0|lastgen') for k in range(5)]
        L.append(f" & High-variance orthogonal (5): range & {min(r[0] for r in rs):.1f}--{max(r[0] for r in rs):.1f} & {f3(min(r[1] for r in rs))}--{f3(max(r[1] for r in rs))} & "
                 f"{f3(min(r[2] for r in rs))}--{f3(max(r[2] for r in rs))} & {f3(min(r[3] for r in rs))}--{f3(max(r[3] for r in rs))} \\\\")
        L.append('\\midrule')
    w('r1_rq5_remove', '\n'.join(L[:-1]))

if __name__ == '__main__':
    rq5_tables()

def sens_figure():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('div', ['#b4470f', '#f47230', '#ececec', '#257de0', '#0b3d7a'])  # diverging, grey midpoint
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for a, tag in zip(ax, ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']):
        g = pd.read_csv(R / f'rq6rev_grid__{tag}.csv').pivot_table(index='h', columns='lam', values='acc')
        base = g[0].iloc[0]
        im = a.imshow(100 * (g.values - base), aspect='auto', cmap=cm, vmin=-4, vmax=4, origin='lower')
        a.set_xticks(range(g.shape[1])); a.set_xticklabels([f'{c:g}' for c in g.columns], fontsize=7)
        a.set_yticks(range(g.shape[0])); a.set_yticklabels([f'{i:g}' for i in g.index], fontsize=7)
        a.set_xlabel('$\\lambda$', fontsize=8); a.set_ylabel('$h$ (years)', fontsize=8); a.set_title(D[tag], fontsize=8.5, loc='left')
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = 100 * (g.values[i, j] - base); a.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=5.5, color='white' if abs(v) > 2.5 else '#191919')
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label('Accuracy change (points)', fontsize=7.5); cb.ax.tick_params(labelsize=7)
    fig.savefig(ROOT / 'paper' / 'figures' / 'sens.pdf', bbox_inches='tight'); plt.close(fig); print('fig sens')

if __name__ == '__main__':
    sens_figure()

def robust_tables():
    h = pd.read_csv(R / 'hard_subsets.csv')
    L = []
    NM = {'all (filtered sample)': 'Evaluation sample', 'early tail': 'Early tail within style', 'late tail': 'Late tail within style',
          'atypical (|y - median| > IQR)': 'Atypical ($|y-m(s)|>$IQR)', 'multi-label file': 'Multi-label files',
          'excluded style outliers': 'Excluded outliers (all)', 'excluded outliers, earlier than P1': '\\quad earlier than P1',
          'excluded outliers, later than P99': '\\quad later than P99'}
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        first = True
        for k, nm in NM.items():
            q = h[(h.model == tag) & (h.subset == k)]
            if not len(q): continue
            r = q.iloc[0]; rg = '--' if pd.isna(r.get('rerank_gain', np.nan)) else f"{100*r.rerank_gain:+.1f}"
            L.append(f"{D[tag] if first else ''} & {nm} & {int(r.n):,} & {f1(r.year_mae)} & {f3(r.style_acc)} & {r.err_dist:.0f} & {rg} \\\\"); first = False
        L.append('\\midrule')
    w('r1_hard', '\n'.join(L[:-1]))
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        p = R / f'memorization__{tag}.json'
        if not p.exists(): continue
        m = json.load(open(p))
        a, na, t, nt, c = m['artist recognised'], m['artist not recognised'], m['title recognised'], m['title not recognised'], m['crop80']
        L.append(f"{D[tag]} & {100*m['artist_recognised']:.1f} & {f1(a['mae'])} / {f1(na['mae'])} & {f1(a['siglip_mae'])} / {f1(na['siglip_mae'])} & "
                 f"{100*a['exact']:.1f} / {100*na['exact']:.1f} & {100*m['title_recognised']:.1f} & {f1(t['mae'])} / {f1(nt['mae'])} & "
                 f"{c['delta']:+.1f} [{c['delta_ci'][0]:+.1f}, {c['delta_ci'][1]:+.1f}] & {100*c['exact_full']:.1f} / {100*c['exact_crop']:.1f} & {m['blank']['median']:.0f} \\\\")
    w('r1_mem', '\n'.join(L))

if __name__ == '__main__':
    robust_tables()

def steer_figure():
    """Held-out dose-response (D1) with control envelopes (D4 high-variance orthogonal, |alpha|=0.3)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    C1, C2, GRAY, INK = '#257de0', '#f47230', '#9a9a9a', '#191919'
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6'})
    tags = [t for t in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'] if (R / f'intervene__{t}__D1.csv').exists()]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for task, a in zip(['year', 'style'], ax):
        for tag, col in zip(tags, [C1, C2]):
            d = pd.read_csv(R / f'intervene__{tag}__D1.csv'); d = d[(d.task == task) & (d['dir'].isin(['global', 'none']))].sort_values('strength')
            a.plot(d.strength, d.mean_shift.fillna(0), color=col, marker='o', ms=3, lw=1.6, label=D[tag])
            m = d['mode'] != 'none'; a.fill_between(d.strength[m], d.shift_lo[m], d.shift_hi[m], color=col, alpha=0.15, lw=0)
            rd = R / f'random_dist__{tag}.csv'
            if rd.exists():
                r = pd.read_csv(rd); r = r[(r.task == task) & (r.family == 'randorth')]
                for s in [-0.3, 0.3]:
                    a.plot([s, s], [r[str(s)].min(), r[str(s)].max()], color=col, lw=4, alpha=0.35, solid_capstyle='butt')
        a.axhline(0, color=GRAY, lw=0.8)
        a.set_xlabel(r'Steering strength $\alpha$ (fraction of mean hidden-state norm)')
        a.set_ylabel('Mean change (years)')
        a.set_title('(a) Answered year' if task == 'year' else '(b) Median year of the chosen style', loc='left', fontsize=8.5, color=INK)
    ax[0].legend(fontsize=7, loc='upper left')
    fig.tight_layout(); fig.savefig(ROOT / 'paper' / 'figures' / 'steer_heldout.pdf'); plt.close(fig); print('fig steer_heldout')

if __name__ == '__main__':
    steer_figure()

def positions_table():
    L = []
    for tag in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
        d2, d1 = _iv(tag, 'D2'), _iv(tag, 'D1')
        if d2 is None: continue
        first = True
        for pos, nm in [('all', 'All positions (main)'), ('prompt', 'Prompt positions (prefill)'), ('last', 'Last prompt token'),
                        ('image', 'Image tokens'), ('gen', 'Generated tokens')]:
            src = d1 if pos == 'all' else d2
            cells = []
            for task in ['year', 'style']:
                for sgn in [-0.3, 0.3]:
                    r = src[(src.task == task) & (src.strength == sgn) & (src.pos == pos) & (src['dir'] == 'global')].iloc[0]
                    cells.append(f"{r.mean_shift:+.0f}")
            L.append(f"{D[tag] if first else ''} & {nm} & " + ' & '.join(cells) + ' \\\\'); first = False
        L.append('\\midrule')
    w('r1_positions', '\n'.join(L[:-1]))

if __name__ == '__main__':
    positions_table()
