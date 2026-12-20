"""Paper tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from results/."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R, T, F = ROOT / 'results', ROOT / 'paper' / 'tables', ROOT / 'paper' / 'figures'
for _d in (ROOT / 'paper' / 'tables', ROOT / 'paper' / 'figures', ROOT / 'results' / 'rev1'): _d.mkdir(parents=True, exist_ok=True)
C1, C2, C3, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#191919', '#666666'
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'legend.frameon': False,
                     'pdf.fonttype': 42})
MODELS = [  # tag, display, family, billions
    ('Qwen3-VL-2B-Instruct', 'Qwen3-VL-2B', 'Qwen3-VL', 2), ('Qwen3-VL-4B-Instruct', 'Qwen3-VL-4B', 'Qwen3-VL', 4),
    ('Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B', 'Qwen3-VL', 8), ('Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B', 'Qwen3-VL', 32),
    ('Qwen2.5-VL-3B-Instruct', 'Qwen2.5-VL-3B', 'Qwen2.5-VL', 3), ('Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-7B', 'Qwen2.5-VL', 7),
    ('Qwen2.5-VL-32B-Instruct', 'Qwen2.5-VL-32B', 'Qwen2.5-VL', 32), ('InternVL3-2B-hf', 'InternVL3-2B', 'InternVL3', 2),
    ('InternVL3-8B-hf', 'InternVL3-8B', 'InternVL3', 8), ('InternVL3-14B-hf', 'InternVL3-14B', 'InternVL3', 14),
    ('InternVL3-38B-hf', 'InternVL3-38B', 'InternVL3', 38), ('llava-1.5-7b-hf', 'LLaVA-1.5-7B', 'LLaVA', 7),
    ('llava-onevision-qwen2-7b-ov-hf', 'LLaVA-OV-7B', 'LLaVA', 7)]
DISP = {m[0]: m[1] for m in MODELS}
f1 = lambda x: f'{x:.1f}'; f3 = lambda x: f'{x:.3f}'.replace('0.', '.', 1) if x < 1 else f'{x:.3f}'

def write(name, body):
    (T / f'{name}.tex').write_text(body); print('table', name)

# ---------- Table: main zero-shot results ----------
s = pd.read_csv(R / 'summary_full.csv').set_index('model'); h = pd.read_csv(R / 'hierarchy_full.csv').set_index('model')
lines = []
for tag, d, fam, b in MODELS:
    r, q = s.loc[tag], h.loc[tag]
    lines.append(f"{d} & {f3(r.style_acc)} & {f3(r.style_bacc)} & {f3(q.family_acc)} & {f1(r.year_mae)} & {r.year_medae:.0f} & "
                 f"{f3(r.year_within10)} & {f3(r.year_same_century)} & {r.err_time_dist_median:.0f} / {r.rand_wrong_time_dist_median:.0f} & {f3(r.consistency_iqr)} \\\\")
    if tag in ('Qwen3-VL-32B-Instruct', 'Qwen2.5-VL-32B-Instruct', 'InternVL3-38B-hf'):
        lines.append('\\midrule')
oof = pd.read_csv(R / 'supervised.csv')
write('main', '\n'.join(lines))

# ---------- Table: hierarchy / year channel ----------
lines = []
for tag, d, fam, b in MODELS:
    q = h.loc[tag]; f = q.frac_family_wrong
    imp_fw = (q.style_implied_mae - (1 - f) * q.style_implied_mae_famok) / f
    lines.append(f"{d} & {f3(f)} & {f1(q.year_mae_famok)} & {f1(q.style_implied_mae_famok)} & {f1(q.mae_family_wrong)} & {f1(imp_fw)} \\\\")
write('hierarchy', '\n'.join(lines))

# ---------- Table: supervised baselines ----------
lines = []
for _, r in oof.iterrows():
    enc = {'-': '--', 'siglip_so400m': 'SigLIP SO400M', 'clip_l14': 'CLIP ViT-L/14'}[r.enc]
    lines.append(f"{enc} & {r.method} & {f1(r.mae)} & {r.medae:.1f} & {f3(r.within10)} & {f3(r.within25)} \\\\")
write('supervised', '\n'.join(lines))

# ---------- Table: probes ----------
lines = []
nl = {t: pd.read_csv(R / f'probe_nl__{t}.csv') for t in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']}
for t in nl:
    p = pd.read_csv(R / f'probe__{t}.csv'); nL = p.layer.max()
    g = nl[t][nl[t].pos == 'generated'].iloc[0]
    for pos, name in [('last', 'last prompt token'), ('img', 'image-token mean')]:
        q = p[p.pos == pos]; by = q.loc[q.year_mae.idxmin()]; bs = q.loc[q.style_acc.idxmax()]
        lines.append(f"{DISP[t]} & {name} & {int(by.layer)}/{nL} & {f1(by.year_mae)} & {f3(by.year_r2)} & {f3(q.resid_r2.max())} & {int(bs.layer)} & {f3(bs.style_acc)} \\\\")
    lines.append(f"{DISP[t]} & generated answer & -- & {f1(g.year_mae)} & {f3(g.year_r2)} & -- & -- & {f3(s.loc[t].style_acc)} \\\\")
    lines.append('\\midrule')
write('probe', '\n'.join(lines[:-1]))
lines = []
for t, d in nl.items():
    for _, r in d[d.pos != 'generated'].iterrows():
        lines.append(f"{DISP[t]} & {r.pos.replace('last','last token').replace('img','image mean')} & {int(r.layer)} & {r.method} & {f1(r.year_mae)} & {f3(r.resid_corr)} \\\\")
    g = d[d.pos == 'generated'].iloc[0]
    lines.append(f"{DISP[t]} & generated answer & -- & -- & {f1(g.year_mae)} & {f3(g.resid_corr)} \\\\")
    lines.append('\\midrule')
write('probe_nl', '\n'.join(lines[:-1]))

# ---------- Table: RQ6 ----------
SRC = [('generated', 'Own generated year'), ('SigLIP kNN year (supervised, external)', 'SigLIP kNN year (supervised)'),
       ('shuffled (control)', 'Shuffled own year (control)'), ('oracle true year', 'True year (upper bound)')]
lines = []
for t in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
    d = json.load(open(R / f'rq6__{t}.json'))
    lines.append(f"{DISP[t]} & No reweighting & {f3(d['base']['acc'])} & {f3(d['base']['bacc'])} & {f3(d['base']['family_acc'])} & -- & -- & -- \\\\")
    for k, name in SRC:
        r = d[k]; ci = r['delta_acc_ci95']
        p = '$<$.001' if r['mcnemar_p'] < 1e-3 else f3(r['mcnemar_p'])
        lines.append(f" & {name} & {f3(r['acc'])} & {f3(r['bacc'])} & {f3(r['family_acc'])} & "
                     f"{100*r['delta_acc']:+.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}] & {100*r['delta_acc_base_family_wrong']:+.1f} / {100*r['delta_acc_base_family_ok']:+.1f} & {p} \\\\")
    lines.append('\\midrule')
write('rq6', '\n'.join(lines[:-1]))
lines = []
SRCW = [('generated', 'Own generated year'), ('SigLIP kNN year (WikiArt-trained)', 'SigLIP kNN year (supervised)'),
        ('shuffled (control)', 'Shuffled own year (control)'), ('oracle Wikidata year', 'Wikidata year (upper bound)')]
for t in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
    d = json.load(open(R / f'rq6_wd__{t}.json'))
    lines.append(f"{DISP[t]} & No reweighting ($\\lambda{{=}}{d['lam']:g}$, $h{{=}}{d['h']:g}$) & {f3(d['base_acc'])} & -- & -- & -- \\\\")
    for k, name in SRCW:
        r = d[k]; p = '$<$.001' if r['mcnemar_p'] < 1e-3 else f3(r['mcnemar_p'])
        lines.append(f" & {name} & {f3(r['acc'])} & {100*r['delta']:+.1f} & {r['fixed']} / {r['broken']} & {p} \\\\")
    lines.append('\\midrule')
write('rq6_wd', '\n'.join(lines[:-1]))

# ---------- Table: second dataset ----------
w = pd.read_csv(R / 'wd_eval.csv')
lines = []
for name, key in [('SigLIP kNN (WikiArt-trained)', 'SigLIP kNN (WikiArt-trained)'), ('Qwen3-VL-8B', 'Qwen3-VL-8B-Instruct'), ('InternVL3-8B', 'InternVL3-8B-hf')]:
    a = w[(w.model == key) & (w.subset == 'all')].iloc[0]; n = w[(w.model == key) & (w.subset == 'no placeholder')].iloc[0]
    st = w[(w.model == key) & (w.subset == 'style (mapped movements)')]
    sx = f"{f3(st.style_acc.iloc[0])} & {st.err_time_dist_median.iloc[0]:.0f} / {st.rand_wrong_time_dist_median.iloc[0]:.0f}" if len(st) else '-- & --'
    lines.append(f"{name} & {f1(a.mae)} & {a.medae:.0f} & {f3(a.within10)} & {f1(n.mae)} & {sx} \\\\")
write('wd', '\n'.join(lines))

# ---------- Table: prompt robustness ----------
rp = pd.read_csv(R / 'robust_prompt.csv')
VN = {'base': 'Base prompt', 'yearB': 'Reworded year prompt', 'styleRev': 'Option list reversed',
      'styleShuf': 'Option list shuffled', 'styleB': 'Reworded style prompt, shuffled list'}
lines = []
for t in ['Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf']:
    for _, r in rp[rp.model == t].iterrows():
        if r.task == 'year':
            lines.append(f"{DISP[t]} & year & {VN[r.variant]} & MAE {f1(r.mae)} & {'--' if r.variant == 'base' else f3(r.agree_base_within5)} & -- \\\\")
        else:
            lines.append(f"{DISP[t]} & style & {VN[r.variant]} & acc {f3(r.acc)} & {'--' if r.variant == 'base' else f3(r.agree_base)} & {r.err_time_dist:.0f} \\\\")
    lines.append('\\midrule')
write('robust_prompt', '\n'.join(lines[:-1]))

# ---------- Table: prominence ----------
fm = pd.read_csv(R / 'robust_fame.csv'); fm = fm[fm.split == 'prom']
lines = []
for tag, d, fam, b in MODELS:
    q = fm[fm.model == tag].set_index('stratum')
    lines.append(f"{d} & " + ' & '.join(f"{f1(q.loc[k,'mae'])} ({q.loc[k,'gap']:+.1f})" for k in ['low', 'mid', 'high'])
                 + ' & ' + ' / '.join(f"{100*q.loc[k,'exact']:.1f}" for k in ['low', 'mid', 'high']) + ' \\\\')
b0 = fm[fm.model == 'Qwen3-VL-8B-Instruct'].set_index('stratum')
lines.append('\\midrule\nSigLIP kNN baseline & ' + ' & '.join(f1(b0.loc[k, 'baseline_mae']) for k in ['low', 'mid', 'high'])
             + ' & ' + ' / '.join(f"{100*b0.loc[k,'exact_baseline']:.1f}" for k in ['low', 'mid', 'high']) + ' \\\\')
write('fame', '\n'.join(lines))

# ---------- Figure 1: scale ----------
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
for (fam, col, mk) in [('Qwen3-VL', C1, 'o'), ('Qwen2.5-VL', C2, 's'), ('InternVL3', C3, 'D')]:
    ms = [m for m in MODELS if m[2] == fam]
    x = [m[3] for m in ms]
    ax[0].plot(x, [s.loc[m[0], 'style_acc'] for m in ms], color=col, marker=mk, ms=5, label=fam)
    ax[1].plot(x, [s.loc[m[0], 'year_mae'] for m in ms], color=col, marker=mk, ms=5, label=fam)
for m in [x for x in MODELS if x[2] == 'LLaVA']:
    for i, k in enumerate(['style_acc', 'year_mae']):
        ax[i].scatter(m[3], s.loc[m[0], k], color=GRAY, marker='^', s=22, zorder=3)
        ax[i].annotate(m[1], (m[3], s.loc[m[0], k]), xytext=(4, 4 if (i == 1 and 'OV' in m[1]) else -2), textcoords='offset points', fontsize=6.5, color=INK2)
sup = oof[(oof.enc == 'siglip_so400m') & (oof.method == 'kNN-20')].mae.iloc[0]
ax[1].axhline(sup, color=INK2, ls='--', lw=1); ax[1].text(40, sup - 1.4, 'supervised SigLIP kNN', ha='right', fontsize=6.5, color=INK2)
for a, yl, t in [(ax[0], 'Style accuracy (27 classes)', '(a) Style'), (ax[1], 'Year MAE (years)', '(b) Creation year')]:
    a.set_xscale('log'); a.set_xticks([2, 4, 8, 16, 32]); a.set_xticklabels(['2', '4', '8', '16', '32'])
    a.set_xlabel('Parameters (billions, log scale)'); a.set_ylabel(yl); a.set_title(t, loc='left', fontsize=9, color=INK)
ax[1].set_ylim(15, 36)
ax[0].legend(loc='lower right', fontsize=7)
fig.tight_layout(); fig.savefig(F / 'scale.pdf'); plt.close(fig); print('fig scale')

# ---------- Figure 2: layer-wise probes ----------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for t, col in [('Qwen3-VL-8B-Instruct', C1), ('InternVL3-8B-hf', C2)]:
    p = pd.read_csv(R / f'probe__{t}.csv'); nL = p.layer.max()
    for pos, ls in [('last', '-'), ('img', ':')]:
        q = p[(p.pos == pos) & (p.layer > 0 if pos == 'last' else True)]
        lab = f"{DISP[t]}, {'last token' if pos == 'last' else 'image mean'}"
        ax[0].plot(q.layer / nL, q.year_mae, color=col, ls=ls, label=lab)
        ax[1].plot(q.layer / nL, q.resid_r2, color=col, ls=ls)
        ax[2].plot(q.layer / nL, q.style_acc, color=col, ls=ls)
    ax[0].axhline(s.loc[t, 'year_mae'], color=col, lw=0.9, ls='--', alpha=0.8)
    ax[2].axhline(s.loc[t, 'style_acc'], color=col, lw=0.9, ls='--', alpha=0.8)
for a, yl, tt in [(ax[0], 'Year MAE (years)', '(a) Year'), (ax[1], 'Within-style $R^2$', '(b) Within-style residual'),
                  (ax[2], 'Style accuracy', '(c) Style')]:
    a.set_xlabel('Relative layer depth'); a.set_ylabel(yl); a.set_title(tt, loc='left', fontsize=9, color=INK)
ax[0].set_ylim(20, 50)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='upper center', ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 0.995))
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(F / 'probe.pdf'); plt.close(fig); print('fig probe')

# ---------- Figure 3: steering ----------
ss = pd.read_csv(R / 'steer_summary.csv')
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True); ax = ax.ravel()
for j, (t, layers) in enumerate([('Qwen3-VL-8B-Instruct', [16, 24, 32]), ('InternVL3-8B-hf', [14, 21, 26])]):
    for k, task in enumerate(['year', 'style']):
        a = ax[2 * j + k]
        for L, col in zip(layers, [C1, C2, C3]):
            q = ss[(ss.model == t) & (ss.task == task) & (ss.layer == L) & (ss.direction == 'time')].sort_values('alpha')
            a.plot(q.alpha, q.mean_year, color=col, marker='o', ms=3, label=f'layer {L}')
        L = layers[1]
        for sd in [0, 1]:
            q = ss[(ss.model == t) & (ss.task == task) & (ss.layer == L) & (ss.direction == 'random') & (ss.seed == sd)]
            q = pd.concat([q, ss[(ss.model == t) & (ss.task == task) & (ss.layer == L) & (ss.direction == 'time') & (ss.alpha == 0)]]).sort_values('alpha')
            a.plot(q.alpha, q.mean_year, color=GRAY, lw=1, ls='--', label=f'random (layer {L})' if sd == 0 else None)
        a.set_title(f"({'abcd'[2*j+k]}) {DISP[t]}, {task}", loc='left', fontsize=8, color=INK)
        a.set_xlabel(r'Steering strength $\alpha$') if j == 1 else None
        a.legend(fontsize=6.3, loc='upper left') if k == 0 else None
ax[0].set_ylabel('Mean answered year'); ax[1].set_ylabel("Median year of chosen style")
ax[2].set_ylabel('Mean answered year'); ax[3].set_ylabel("Median year of chosen style")
fig.tight_layout(); fig.savefig(F / 'steer.pdf'); plt.close(fig); print('fig steer')

# ---------- Appendix tables ----------
import sys
sys.path.insert(0, str(ROOT / 'scripts'))
from common import STYLE_NAMES, PROMPTS
stt = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
lines = [f"{STYLE_NAMES[k]} & {r.n_dated:.0f} & {(ev['style'] == k).sum()} & {r.p01:.0f} & {r.p25:.0f} & {r['median']:.0f} & {r.p75:.0f} & {r.p99:.0f} \\\\"
         for k, r in stt.sort_values('median').iterrows()]
write('styletime', '\n'.join(lines))
lines = []
for tag, d, fam, b in MODELS:
    e = json.load(open(R / f'eval__{tag}__full.json'))
    m, bi = e['year_mae_by_century'], e['year_signed_bias_by_century']
    lines.append(f"{d} & " + ' & '.join(f"{m[c]:.1f} ({bi[c]:+.0f})" for c in ['1400', '1500', '1600', '1700', '1800', '1900', '2000']) + ' \\\\')
write('century', '\n'.join(lines))
(T / 'prompts.tex').write_text('\\begin{quote}\\small\\textbf{Style:} ' + PROMPTS['style'] + '\\end{quote}\n'
                               '\\begin{quote}\\small\\textbf{Year:} ' + PROMPTS['year'] + '\\end{quote}\n')
