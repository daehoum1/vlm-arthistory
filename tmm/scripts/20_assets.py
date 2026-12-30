"""All figures, tables and in-text numbers of the TMM manuscript, generated from results/agg (and, for the earlier behavioral and
probing results, from ../results).  usage: 20_assets.py  -> paper/figures/*.pdf, paper/tables/*.tex, paper/tables/numbers.tex"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
F, TB = T / 'paper/figures', T / 'paper/tables'; Q, V = 'Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'
COL = {Q: '#E3170D', V: '#0A2FA0'}; NM = {Q: 'Qwen3-VL-8B', V: 'InternVL3-8B'}; short = lambda t: t.replace('-Instruct', '').replace('-hf', '')
A = T / 'results/agg'; rd = lambda f: pd.read_csv(A / f) if (A / f).exists() else None
C, K, FM, FC = rd('conditions.csv'), rd('contrasts.csv'), rd('format.csv'), rd('format_contrasts.csv')
NUM = {}
def num(k, v): NUM[k] = v
z0 = lambda x, d=1: 0.0 if abs(x) < .5 * 10 ** -d else x      # no negative zeros
s1 = lambda x, d=1: f'{z0(x, d):.{d}f}'.replace('-', '$-$') if x == x else '--'; sg = lambda x, d=1: (f'{z0(x, d):+.{d}f}' if z0(x, d) else f'{0:.{d}f}').replace('-', '$-$'); acc = lambda x: f'{x:.3f}'.lstrip('0') if x >= 0 else '$-$' + f'{-x:.3f}'.lstrip('0')
ci = lambda lo, hi, d=1: f'[{z0(lo, d):.{d}f}, {z0(hi, d):.{d}f}]'.replace('-', '$-$'); pv = lambda p: '$<$.001' if p < .001 else f'{p:.3f}'.lstrip('0')
def cond(m, ds, sub, task, c):
    r = C[(C.model == m) & (C.ds == ds) & (C['sample'] == sub) & (C.task == task) & (C.cond == c)]; return r.iloc[0] if len(r) else None
def con(fam, out, m, ds='wd', sub='common'):
    r = K[(K.family == fam) & (K.outcome == out) & (K.model == m) & (K.ds == ds) & (K['sample'] == sub)]; return r.iloc[0] if len(r) else None
def save(name, lines): (TB / f'{name}.tex').write_text('\n'.join(lines) + '\n'); print('table', name, len(lines))
LAB = [('none', 'No intervention'), ('rm|time|three|1', 'Time direction'), ('rm|time|three|0.5', r'Time direction, $\beta=0.5$'), ('rm|time|mid|1', 'Time direction, middle layer'), ('rm|pc1|three|1', 'PC1'),
       ('rm|pc2orth|three|1', 'Orthogonal PC'), ('mt|pc2orth|three|1', 'Orthogonal PC, matched'), ('mt|rand', 'Random, matched (5)')]
GRP = {'mt|rand': ['mt|randorth0|three|1', 'mt|randorth1|three|1', 'mt|randorth2|three|1', 'mt|rand0|three|1', 'mt|rand1|three|1'], 'rm|randorth': [f'rm|randorth{i}|three|1' for i in range(5)], 'rm|shuf': [f'rm|shuf{i}|three|1' for i in range(3)]}
def main_table(ds, sub, name):
    L = []
    for m in (Q, V):
        for i, (c, lab) in enumerate(LAB):
            cs = GRP.get(c, [c]); y = [cond(m, ds, sub, 'year', x) for x in cs]; s = [cond(m, ds, sub, 'style', x) for x in cs]
            if any(x is None for x in y + s): continue
            rg = lambda q, f: f(q[0]) if len(q) == 1 else (f(min(q)) if f(min(q)) == f(max(q)) else f'{f(min(q))}' + (' to ' if f is sg else '--') + f'{f(max(q))}')
            g = lambda R, k: [r[k] for r in R]; one = len(cs) == 1 and c != 'none'
            L.append(' & '.join([(r'\multirow{%d}{*}{%s}' % (len(LAB), NM[m])) if i == 0 else '', lab, rg(g(y, 'mae'), s1), (sg(y[0].d_mae) + ' ' + ci(y[0].d_mae_lo, y[0].d_mae_hi)) if one else ('--' if c == 'none' else rg(g(y, 'd_mae'), sg)), rg(g(y, 'r'), acc),
                                  rg(g(s, 'acc'), acc), (sg(s[0].d_acc) + ' ' + ci(s[0].d_acc_lo, s[0].d_acc_hi)) if one else ('--' if c == 'none' else rg(g(s, 'd_acc'), sg)), *(['--'] * 4 if c == 'none' else [rg(g(s, k), s1) for k in ('changed', 'cw', 'wc', 'ww')])]) + r' \\')
        if m == Q: L.append(r'\midrule')
    save(name, L)
def fig_main():
    rows = [('rm|time|three|1', 'Time direction'), ('rm|pc1|three|1', 'First principal component'), ('rm|time|three|0.5', r'Time direction, $\beta=0.5$'), ('rm|time|mid|1', 'Time direction, middle layer'), ('rm|pc2orth|three|1', 'Orthogonal PC'), ('mt|pc2orth|three|1', 'Orthogonal PC, matched'), ('rm|period|three|1', 'Century subspace (6)'), ('rm|style|three|1', 'Style subspace (26)'), ('rm|pcS|three|1', 'Orthogonal PCs (26)')]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.55), sharey=True)
    for j, (task, k, t) in enumerate([('year', 'd_mae', 'Change of year MAE (years)'), ('style', 'd_acc', 'Change of style accuracy (points)'), ('style', 'changed', 'Style answers that change (%)')]):
        for i, (c, _) in enumerate(rows):
            for m, o, mk in ((Q, .17, 'o'), (V, -.17, 's')):
                for ds, sub, off, fc in (('wd', 'common', 0, COL[m]), ('wa', 'wa', -.13 if o > 0 else -.13, 'white')):
                    r = cond(m, ds, sub, task, c)
                    if r is None: continue
                    yy = len(rows) - i + o + off; ax[j].plot([r[k + '_lo'], r[k + '_hi']], [yy, yy], color=COL[m], lw=.9, alpha=1 if ds == 'wd' else .55); ax[j].plot(r[k], yy, mk, ms=3.6, mfc=fc, mec=COL[m], mew=.8, label=(NM[m] + (', Wikidata' if ds == 'wd' else ', WikiArt')) if i == 0 else None)
        ax[j].axvline(0, color='#888', lw=.6, zorder=0); ax[j].set_xlabel(t); ax[j].set_title('(' + 'abc'[j] + ')', loc='left', fontweight='bold')
        for i in range(len(rows)): ax[j].axhline(len(rows) - i + .5, color='#e6e6e6', lw=.5, zorder=0)
    ax[0].set_yticks([len(rows) - i for i in range(len(rows))]); ax[0].set_yticklabels([l for _, l in rows]); ax[0].set_ylim(.4, len(rows) + .6); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc='upper center', frameon=False, bbox_to_anchor=(.55, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(F / 'removal.pdf'); plt.close(fig)
def fig_axes():
    """(a) year readability along the visual-to-answer path; (b) alignment of the year axes of different questions by layer;
    (c) alignment of the year axis with the first principal component"""
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1])); nl = {Q: 36, V: 28}
    for m in (Q, V):
        p = pd.read_csv(OLD / f'probe__{m}.csv'); vp = pd.read_csv(OLD / f'rev1/visual_probe__{m}.csv')
        for pos, ls in (('last', '-'), ('img', ':')): q = p[(p.pos == pos) & (p.layer > 0)]; ax[0].plot(q.layer / nl[m], q.year_mae, ls, color=COL[m], lw=1.3)
        b = vp[vp.features == 'vis_mean']; ax[0].plot(-1 + .97 * b.layer / b.layer.max(), b.year_mae, '--', color=COL[m], lw=1.1)
    ax[0].axhline(30.3, color='#777', lw=.7, zorder=0); ax[0].text(-.98, 29.3, 'SigLIP embedding', fontsize=6.5, color='#555', va='top'); ax[0].axvline(0, color='#bbb', lw=.6)
    ax[0].set_ylim(18, 118); ax[0].set_xticks([-1, -.5, 0, .5, 1]); ax[0].set_xticklabels(['0', '.5', '1 | 0', '.5', '1']); ax[0].set_xlabel('vision encoder  |  language model, relative depth'); ax[0].set_ylabel('Year MAE, linear probe')
    h = [plt.Line2D([], [], color=COL[m], lw=1.3, label=NM[m]) for m in (Q, V)] + [plt.Line2D([], [], color='#444', ls=k, lw=1.2, label=l) for k, l in (('--', 'vision blocks'), (':', 'image tokens'), ('-', 'answer position'))]
    ax[0].legend(handles=h, frameon=False, loc='upper right', handlelength=1.8, labelspacing=.25)
    LS = {'style': ('-', 'style'), 'ab': ('--', 'before/after'), 'copy': (':', 'copy a number')}
    for m in (Q, V):
        d = rd(f'axes_all__{m}.csv')
        if d is not None:
            d = d[d.q1 == 'year']; g = {'style': d[d.q2 == 'style'].set_index('layer').cos, 'copy': d[d.q2 == 'copy'].set_index('layer').cos, 'ab': d[d.q2.str.match('ab|ba')].groupby('layer').cos.mean()}
            for k, (ls, _) in LS.items(): ax[1].plot((g[k].index + 1) / nl[m], g[k].values, ls, color=COL[m], lw=1.25)
        z = A / f'refill__{m}.npz'
        if z.exists():
            z = np.load(z, allow_pickle=True); w = wikidata().set_index('file').loc[z['files']]; y = w.year.values.astype(float); L = z['layers']; X = (L + 1) / nl[m]; r = lambda c: [np.corrcoef(z[c][:, j, 1], y)[0, 1] if z[c][:, j, 1].std() > .02 * z['none'][:, j, 0].std() else 0 for j in range(len(L))]
            ax[2].plot(X, r('none'), '--', color=COL[m], lw=1.0); ax[2].plot(X, r('three_sites'), '-', color=COL[m], lw=1.5); ax[2].plot([(q + 1) / nl[m] for q in MODELS[m][2]], [r('three_sites')[list(L).index(q)] for q in MODELS[m][2]], 'o', ms=3.4, color=COL[m])
    ax[1].set_ylim(0, 1.03); ax[1].set_xlabel('language model, relative depth'); ax[1].set_ylabel(r'$|\cos|$ with axis of year question'); ax[2].set_ylim(-.42, 1.03); ax[2].set_xlabel('language model, relative depth'); ax[2].set_ylabel('$r$ of year and position on axis'); ax[2].axhline(0, color='#aaa', lw=.5, zorder=0)
    ax[1].legend(handles=[plt.Line2D([], [], color='#444', ls=ls, lw=1.2, label=l) for ls, l in LS.values()], frameon=False, loc='upper right', handlelength=1.9, labelspacing=.25, title='other question', title_fontsize=7)
    ax[2].legend(handles=[plt.Line2D([], [], color='#444', ls='--', lw=1.0, label='no intervention'), plt.Line2D([], [], color='#444', lw=1.5, marker='o', ms=3.4, label='removed at dots')], frameon=False, loc='lower left', handlelength=1.9, labelspacing=.25)
    for j in range(3): ax[j].set_title('(' + 'abc'[j] + ')', loc='left', fontweight='bold')
    fig.tight_layout(w_pad=1.0); fig.savefig(F / 'axes.pdf'); plt.close(fig)
def state_table():
    """what the answer-position states contain after the actual intervention against what the model answers, same 1,071 paintings"""
    L = []; rm = set(wikiart('rev_remove').file)
    for m in (Q, V):
        f = A / f'poststates_pred__{m}.npz'
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True); k = np.array([x in rm for x in z['files']]); y = z['year'][k]; lay = MODELS[m][2][-1]; mae = lambda c, p: float(abs(z[f'{c}|{lay}|{p}'][k] - y).mean())
        for c, lab, cc in (('none', 'No intervention', 'none'), ('matched', 'Matched control', 'mt|pc2orth|three|1'), ('time', 'Time direction removed', 'rm|time|three|1'), ('pc1', 'PC1 removed', 'rm|pc1|three|1')):
            r = cond(m, 'wa', 'wa', 'year', cc); L.append(' & '.join([(r'\multirow{4}{*}{%s}' % NM[m]) if c == 'none' else '', lab] + [f'{mae(c, p):.1f}' for p in ('ridge', 'mlp', 'knn')] + [f'{r.mae:.1f}' if r is not None else '--']) + r' \\')
            for p in ('ridge', 'mlp', 'knn'): num(f'St{dict(none="None", matched="Match", time="Time", pc1="Pc")[c]}{p.capitalize()}{"Q" if m == Q else "V"}', f'{mae(c, p):.1f}')
        if m == Q: L.append(r'\midrule')
    save('state', L)
def behavior_table():
    d = pd.read_csv(OLD / 'rev1/dating_all.csv').set_index('model'); e = pd.read_csv(OLD / 'rev1/errors_all.csv').set_index('model'); sm = pd.read_csv(OLD / 'summary_full.csv').set_index('model')
    pc = [c for c in e.columns if c.startswith('perm') and 'cross' not in c and c.endswith('median')][0]
    ks = [['Qwen3-VL-2B-Instruct', 'Qwen3-VL-4B-Instruct', Q, 'Qwen3-VL-32B-Instruct'], ['Qwen2.5-VL-3B-Instruct', 'Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-32B-Instruct'], ['InternVL3-2B-hf', V, 'InternVL3-14B-hf', 'InternVL3-38B-hf'], ['llava-1.5-7b-hf', 'llava-onevision-qwen2-7b-ov-hf'], ['Qwen3.5-9B', 'InternVL3_5-8B-HF']]
    nm = {'llava-1.5-7b-hf': 'LLaVA-1.5-7B', 'llava-onevision-qwen2-7b-ov-hf': 'LLaVA-OV-7B', 'InternVL3_5-8B-HF': 'InternVL3.5-8B'}; L = []
    for g in ks:
        for m in g: r, q = d.loc[m], e.loc[m]; L.append(f"{nm.get(m, short(m))} & {acc(sm.style_acc[m])} & {r.mae_micro:.1f} [{r.mae_lo:.1f}, {r.mae_hi:.1f}] & {r.mae_century_macro:.1f} & {q.median_d:.0f} / {q[pc]:.0f} " + r'\\')
        L.append(r'\midrule')
    L += [r'SigLIP, supervised & .547 & 22.6 [20.5, 24.7] & 32.8 & 20 / 60 \\', r'CLIP, supervised & .493 & 28.9 [25.9, 32.1] & 43.7 & 22 / 66 \\']; save('behavior', L)
def scales():
    """mean state norm and SD of the training projections at the middle layer (from the direction files, cached as a small CSV)"""
    f = A / 'direction_scales.csv'; fs = {m: T / 'results/directions' / f'{m}.npz' for m in (Q, V)}
    if all(x.exists() for x in fs.values()):
        R = []
        for m, x in fs.items(): D = np.load(x, allow_pickle=True); L = MODELS[m][3]; R += [dict(model=m, key='nbar', value=float(D[f'nbar|ext|{L}']))] + [dict(model=m, key=k, value=float(np.ravel(D[f'sd|{k}|ext|{L}'])[0])) for k in ('time', 'pc1', 'pc2orth')]
        pd.DataFrame(R).to_csv(f, index=False)
    return pd.read_csv(f)
def site_table():
    """addition and removal at the same layer, positions and paintings (Wikidata common sample)"""
    S10 = __import__('importlib').import_module('10_stats'); L = []; d, W, _, _ = S10.sample('wd', 'common'); per = S10.med; j = lambda *x: ' & '.join(x) + r' \\'
    for m, t in ((Q, 'Q'), (V, 'V')):
        mid = MODELS[m][3]; SC = scales().query('model == @m').set_index('key').value; nb = SC['nbar']; sd = lambda k: SC[k]; g = lambda c, q: S10.pred(m, 'wd', q, c, d.index); n0, s0 = g('none', 'year'), g('none', 'style')
        if n0 is None or s0 is None: continue
        p0 = pd.Series(s0).map(per).values.astype(float); L.append(r'\multicolumn{7}{l}{\emph{%s}, layer %d} \\' % (NM[m], mid)); raw = S10.raw(m, 'wd', 'year')
        for lab, k, a in [('Time', 'time', .05), ('Time', 'time', .3), ('PC1', 'pc1', .3), ('Orth.', 'pc2orth', .3)]:
            p, n = g(f'add|{k}|mid|{a:g}', 'year'), g(f'add|{k}|mid|{-a:g}', 'year'); sp, sn = pd.Series(g(f'add|{k}|mid|{a:g}', 'style')), pd.Series(g(f'add|{k}|mid|{-a:g}', 'style')); ok = ~np.isnan(p) & ~np.isnan(n) & ~np.isnan(n0); dp, dm = np.where(ok, p - n0, np.nan), np.where(ok, n - n0, np.nan)
            Ae, Se, ab = S10.mean((dp - dm) / 2, W), S10.mean((dp + dm) / 2, W), S10.mean((abs(dp) + abs(dm)) / 2, W); q = S10.mean((sp.map(per).values.astype(float) - sn.map(per).values.astype(float)) / 2, W); ch = 50 * ((sp.values != s0).mean() + (sn.values != s0).mean())
            L.append(j(f'{lab}, $\\alpha=\\pm{a:g}$', s1(a * nb / sd(k)), f'{sg(Ae.x)} {ci(*Ae.ci, 0)}', sg(Se.x), s1(ab.x), f'{sg(q.x)} {ci(*q.ci, 0)}', s1(ch, 0)))
            if k == 'time': num(f'Site{t}{"Small" if a < .1 else "Big"}', s1(Ae.x)); num(f'Site{t}{"SmallSty" if a < .1 else "Sty"}', s1(q.x))
        for lab, k in (('Remove time', 'time'), ('Remove PC1', 'pc1'), ('Remove orth.', 'pc2orth')):
            c = f'rm|{k}|mid|1'; r, q = cond(m, 'wd', 'common', 'year', c), cond(m, 'wd', 'common', 'style', c); dn = np.mean([x[str(mid)][2] for x in raw[raw.cond == c].d if str(mid) in x]); L.append(j(lab, s1(dn / sd(k)), f'{sg(r["shift"])} {ci(r.shift_lo, r.shift_hi, 0)}', '--', s1(r.absshift), f'{sg(q["shift"])} {ci(q.shift_lo, q.shift_hi, 0)}', s1(q.changed, 0)))
            if k == 'time': num(f'Site{t}RemSd', s1(dn / sd(k)))
        if m == Q: L.append(r'\midrule')
    save('site', L)
def fig_format():
    """balanced accuracy of the threshold judgment in both formats, by condition"""
    cs = [('none', 'None'), ('rm|time|three|1', 'Time'), ('rm|time|dense|1', 'Time, all later'), ('rm|pc1|three|1', 'PC1'), ('mt|pc2orth|three|1', 'Matched'), ('rm|pc2orth|three|1', 'Orth. PC')]
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 2.75), sharey=True, sharex=True)
    for i, Th in enumerate((T2, T1)):
        for j, m in enumerate((Q, V)):
            a = ax[i, j]
            for x, (c, l) in enumerate(cs):
                r = FM[(FM.model == m) & (FM.ds == 'wd') & (FM['sample'] == 'common') & (FM['T'] == Th) & (FM.cond == c)]
                if not len(r): continue
                r = r.iloc[0]
                for k, o, mk, fc in (('ba_year', -.13, 'o', COL[m]), ('ba_ab', .13, 'D', 'white')):
                    a.plot([x + o] * 2, [100 * r[k + '_lo'], 100 * r[k + '_hi']], color=COL[m], lw=.9); a.plot(x + o, 100 * r[k], mk, ms=3.8, mfc=fc, mec=COL[m], mew=.9)
            a.axhline(50, color='#999', lw=.6, ls=':'); a.set_ylim(42, 101); a.set_xticks(range(len(cs))); a.set_xticklabels([l for _, l in cs], rotation=35, ha='right')
            if i == 0: a.set_title(NM[m], fontsize=8)
            if j == 0: a.set_ylabel(f'before {Th}?\nbal. accuracy (%)')
            if i == 0 and j == 0: a.text(.98, 51, 'chance', transform=a.get_yaxis_transform(), fontsize=6, color='#777', ha='right', va='bottom')
    h = [plt.Line2D([], [], marker='o', ls='', color='#444', ms=4, label='from generated year'), plt.Line2D([], [], marker='D', ls='', mfc='white', mec='#444', ms=3.8, label='A/B answer')]
    fig.legend(handles=h, ncol=2, loc='upper center', frameon=False, bbox_to_anchor=(.55, 1.02)); fig.tight_layout(rect=(0, 0, 1, .95), h_pad=.4, w_pad=.4); fig.savefig(F / 'format.pdf'); plt.close(fig)
def full_table(ds, sub, name, order):
    L = []
    for c, lab in order:
        if c is None: L.append(r'\addlinespace[1.5pt]\multicolumn{11}{l}{\emph{%s}} \\' % lab); continue
        cs = c if isinstance(c, list) else [c]; row = [lab]
        rg = lambda x, f: f(x[0]) if len(x) == 1 or f(min(x)) == f(max(x)) else f'{f(min(x))}--{f(max(x))}'
        for m in (Q, V):
            y, q = [cond(m, ds, sub, 'year', x) for x in cs], [cond(m, ds, sub, 'style', x) for x in cs]
            y = [r if r is not None and r.fail < .1 else None for r in y]; q = [r if r is not None and r.fail < .1 else None for r in q]
            row += [rg([r.mae for r in y], s1), rg([r.r for r in y], acc), rg([r.absshift for r in y], lambda x: s1(x, 0))] if all(r is not None and r.mae == r.mae for r in y) else ['--'] * 3
            row += [rg([r.acc for r in q], acc), rg([r.changed for r in q], s1)] if all(r is not None and r.acc == r.acc for r in q) else ['--'] * 2
        if any(x != '--' for x in row[1:]): L.append(' & '.join(row) + r' \\')
    save(name, L)
ORDER = ([('none', 'No intervention'), (None, 'Removal of the time direction')] + [(f'rm|time|{w}|{x}', t) for w, x, t in (('three', '1', 'Three layers'), ('three', '0.5', r'Three layers, $\beta=0.5$'), ('s1', '1', 'First layer only'), ('mid', '1', 'Second (middle) layer only'), ('s3', '1', 'Third layer only'), ('w1', '1', 'Window from first to second'), ('w2', '1', 'Window from second to third'), ('w3', '1', 'Window from third to last but one'), ('densex', '1', 'All later layers but the last'), ('dense', '1', 'All later layers'))] + [('pl|time|three|1', 'Three layers, last prompt token only'), ('pg|time|three|1', 'Three layers, generated tokens only'), ('pl|time|w2|1', 'Window, last prompt token only'), ('pg|time|w2|1', 'Window, generated tokens only')]
         + [(None, 'Controls')] + [('rm|pc1|three|1', 'PC1, three layers'), ('rm|pc1|mid|1', 'PC1, middle layer'), ('rm|pc1|dense|1', 'PC1, all later layers'), ('rm|pc2orth|three|1', 'Orthogonal PC, three layers'), ('rm|pc2orth|mid|1', 'Orthogonal PC, middle layer'), ('rm|pc2orth|dense|1', 'Orthogonal PC, all later layers'), ('mt|pc2orth|three|1', 'Matched, orthogonal PC, three layers'), ('mt|pc2orth|dense|1', 'Matched, orthogonal PC, all later layers'),
            ([f'mt|randorth{i}|three|1' for i in range(3)], 'Matched, high-variance random (3)'), ([f'mt|rand{i}|three|1' for i in range(2)], 'Matched, isotropic random (2)'), ([f'mi|pc2orth@{i}|three|1' for i in range(3)], 'Cumulatively matched, three layers (3)'), ([f'mi|{d}|densex|1' for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')], 'Cumulatively matched, all but last (5)'), ([f'mi|{d}|w2|1' for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')], 'Cumulatively matched, second to third (5)'),
            ([f'rm|randorth{i}|three|1' for i in range(5)], 'High-variance random (5)'), ([f'rm|shuf{i}|three|1' for i in range(3)], 'Shuffled years (3)'), ('rm|between|three|1', 'Between-style direction'), ('rm|within|three|1', 'Within-style direction'), ('rm|shufws|three|1', 'Years shuffled within styles')]
         + [(None, 'Subspaces and directions of the style question, three layers')] + [('rm|period|three|1', 'Century means (rank 6)'), ('rm|pcP|three|1', '\\quad equally many orthogonal PCs'), ('rm|style|three|1', 'Style means (rank 26)'), ('rm|pcS|three|1', '\\quad equally many orthogonal PCs'), ('rmc|timeS|three|1', 'Year axis of the style question'), ('mtc|pc2orthS|three|1', '\\quad matched orthogonal PC'), ('rmc|periodS|three|1', 'Century means of the style question'), ('rmc|pcPS|three|1', '\\quad equally many orthogonal PCs')]
         + [(None, 'Addition at the middle layer')] + [(f'add|{k}|mid|{a}', f'{n}, $\\alpha={a}$'.replace('=-', '=-')) for k, n in (('time', 'Time'), ('pc1', 'PC1'), ('pc2orth', 'Orthogonal PC')) for a in (['-0.3', '-0.05', '0.05', '0.3'] if k == 'time' else ['-0.3', '0.3'])]
         + [(None, 'Attention knockout')] + [(f'ko|{a}|{w}', f'{n}, {w} layers' if w == 'all' else f'{n}, {w} third') for a, n in (('img', 'Image tokens'), ('post', 'Question tokens')) for w in ('all', 'early', 'middle', 'late')] + [('kr|img|time', 'Image tokens from first site, with time removal')])
def fig_window():
    """removal of the time direction at single layers and in every layer of a window; controls with the same total displacement"""
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 2.75), sharex='col', sharey='row'); xs = [('s1', 0), ('w1', 1), ('s2', 2), ('w2', 3), ('s3', 4), ('w3', 5)]; MI = ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')
    for j, m in enumerate((Q, V)):
        R = MODELS[m][2]; nl = MODELS[m][1]; lab = [f'{R[0]}', f'{R[0]}\N{EN DASH}{R[1] - 1}', f'{R[1]}', f'{R[1]}\N{EN DASH}{R[2] - 1}', f'{R[2]}', f'{R[2]}\N{EN DASH}{nl - 2}']; k_ = 5 if R[2] == nl - 2 else 6
        for i, (task, k) in enumerate((('year', 'd_mae'), ('style', 'd_acc'))):
            a = ax[i, j]
            for w, x in xs[:k_]:
                for n, d in enumerate(MI):
                    r = cond(m, 'wd', 'common', task, f'mi|{d}|{w}|1')
                    if r is not None: a.plot(x + .12 + .07 * n, r[k], 's', ms=2.6, mfc='white', mec='#777', mew=.7)
                r = cond(m, 'wd', 'common', task, f'rm|time|{w}|1')
                if r is not None: a.plot([x - .15] * 2, [r[k + '_lo'], r[k + '_hi']], color=COL[m], lw=1); a.plot(x - .15, r[k], 'o', ms=4, color=COL[m])
            a.axhline(0, color='#999', lw=.6, zorder=0); a.set_xticks(range(k_)); a.set_xticklabels(lab[:k_], rotation=40, ha='right', fontsize=6.6)
            for x in (1, 3, 5)[:3 if k_ == 6 else 2]: a.axvspan(x - .45, x + .45, color='#f1f1f1', zorder=-1, lw=0)
        ax[0, j].set_title(NM[m], fontsize=8); ax[1, j].set_xlabel('layers with removal')
    ax[0, 0].set_ylabel('Change of\nyear MAE'); ax[1, 0].set_ylabel('Change of style\naccuracy (points)'); h = [plt.Line2D([], [], marker='o', ls='', color='#444', ms=4, label='time direction'), plt.Line2D([], [], marker='s', ls='', mfc='white', mec='#777', ms=3, label='matched controls')]
    ax[0, 1].legend(handles=h, frameon=False, loc='upper left', handletextpad=.2, borderpad=0, fontsize=6.6); fig.align_ylabels(ax[:, 0]); fig.tight_layout(w_pad=.4, h_pad=.4); fig.savefig(F / 'window.pdf'); plt.close(fig)
def fig_letter():
    d = rd('letter_axis.csv'); fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.45), sharey=True)
    for j, m in enumerate((Q, V)):
        q = d[d.model == m]
        for k, ls, l in (('order1773', '-', '$T=1773$'), ('order1907', '--', '$T=1907$')): ax[j].plot(q.layer, q[k], ls, color=COL[m], lw=1.3, label=l)
        for L in MODELS[m][2]: ax[j].axvline(L, color='#ccc', lw=.7, zorder=0)
        ax[j].axhline(0, color='#999', lw=.6); ax[j].set_ylim(-1, 1.05); ax[j].set_title(NM[m], fontsize=8); ax[j].set_xlabel('decoder layer'); 
    ax[0].set_ylabel('cosine between\nletter orders'); fig.legend(handles=[plt.Line2D([], [], color='#444', ls=k, lw=1.2, label=l) for k, l in (('-', '$T=1773$'), ('--', '$T=1907$'))], ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.55, 1.04), fontsize=6.8); fig.tight_layout(w_pad=.4, rect=(0, 0, 1, .95)); fig.savefig(F / 'letter.pdf'); plt.close(fig)
def fig_matrix():
    """leading component of one question removed (window) while another is answered; shade = share of performance lost"""
    M = rd('matrix_window.csv'); ABQ = [f'{o}{t}' for t in (T1, T2) for o in ('ab', 'ba')]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=True); rows = ['none', 'year', 'style', 'same', 'other', 'copy']; lab = ['none', 'year', 'style', 'before/after, same', 'before/after, others', 'copy']; cols = ['year', 'style', 'auc', 'ba', 'copy']; ch = np.array([0, 1 / 27, .5, .5, 0])
    for j, m in enumerate((Q, V)):
        P1, P2 = (M[M.model == m].pivot(index='source', columns='target', values=k) for k in ('perf', 'second')); X = np.full((6, 5), np.nan); t = 'Q' if m == Q else 'V'
        for i, r in enumerate(rows):
            for k, c in enumerate(cols):
                D = P2 if c == 'ba' else P1
                if c in ('auc', 'ba'): X[i, k] = np.mean([D.loc[x, x] for x in ABQ]) if r == 'same' else np.mean([D.loc[x, y] for x in ABQ for y in ABQ if x != y]) if r == 'other' else np.mean([D.loc[r, y] for y in ABQ])
                elif r == 'same': X[i, k] = np.mean([D.loc[x, c] for x in ABQ])
                elif r != 'other': X[i, k] = D.loc[r, c]
                if X[i, k] == X[i, k]: num(f'X{t}{r.capitalize()}{c.capitalize()}', acc(X[i, k]))
        num(f'X{t}PcWinUmae', s1(P2.loc['year', 'year'] - P2.loc['none', 'year'])); R = np.clip((X - ch) / (X[0] - ch), 0, 1); ax[j].imshow(np.where(np.isnan(R), 1, R), cmap=matplotlib.colors.LinearSegmentedColormap.from_list('r', [COL[m], '#ffffff']), vmin=-.15, vmax=1, aspect='auto')
        for i in range(6):
            for k in range(5): ax[j].text(k, i, '' if X[i, k] != X[i, k] else acc(X[i, k]).replace('$-$', '\N{MINUS SIGN}') if X[i, k] < .9995 else '1.00', ha='center', va='center', fontsize=6.3, color='white' if X[i, k] == X[i, k] and R[i, k] < .15 else 'black')
        ax[j].set_xticks(range(5)); ax[j].set_xticklabels(['year\n$r$', 'style\nacc.', 'b/a\nAUC', 'b/a\nbal.', 'copy\nacc.'], fontsize=6.4); ax[j].set_yticks(range(6)); ax[j].set_yticklabels(lab, fontsize=6.6); ax[j].set_title(NM[m], fontsize=8); ax[j].tick_params(length=0); ax[j].axhline(.5, color='#444', lw=.6)
        for sp in ax[j].spines.values(): sp.set_visible(False)
    ax[0].set_ylabel('component removed'); fig.supxlabel('question answered', fontsize=8, y=.03); fig.tight_layout(w_pad=.3); fig.savefig(F / 'matrix.pdf'); plt.close(fig)
def matrix_table():
    M = rd('matrix.csv'); L = []
    if M is None: return
    nm = {'none': 'No removal', 'year': 'Year', 'style': 'Style', f'ab{T1}': f'{T1}, A before', f'ba{T1}': f'{T1}, B before', f'ab{T2}': f'{T2}, A before', f'ba{T2}': f'{T2}, B before', 'copy': 'Copy'}
    for m in (Q, V):
        q = M[M.model == m]
        if not len(q): continue
        L.append(r'\multicolumn{8}{l}{\emph{%s}} \\' % NM[m])
        for r in nm: L.append(' & '.join([nm[r]] + [acc(x.perf.iloc[0]) if x.perf.iloc[0] < .9995 else '1.00' for x in [q[(q.source == r) & (q.target == c)] for c in list(nm)[1:]]]) + r' \\')
        if m == Q: L.append(r'\midrule')
    save('matrix', L)
def century_table():
    S10 = __import__('importlib').import_module('10_stats'); L = []
    for ds, sub, lab in (('wd', 'common', 'Wikidata'), ('wa', 'wa', 'WikiArt')):
        d = S10.sample(ds, sub)[0]; y = d.year.values.astype(float); c = np.clip(y // 100, 14, 20)
        L.append(f'{lab}, paintings & ' + ' & '.join(str(int((c == k).sum())) for k in range(14, 21)) + r' \\')
        for m in (Q, V):
            for cd, t in (('none', 'intact'), ('rm|time|w2|1', 'axis empty')):
                p = S10.pred(m, ds, 'year', cd, d.index)
                if p is None: continue
                L.append(f'\\quad {NM[m]}, {t} & ' + ' & '.join(s1(np.nanmean(abs(p - y)[c == k]), 0) for k in range(14, 21)) + r' \\')
        if ds == 'wd': L.append(r'\midrule')
    save('century', L)
def strict_wa_table():
    L = []
    for m in (Q, V):
        for i, (c, lab) in enumerate([x for x in LAB if not x[0] in ('none',) and x[0] not in GRP]):
            row = [(r'\multirow{6}{*}{%s}' % NM[m]) if i == 0 else '', lab]
            for ds, sub in (('wd', 'strict'), ('wa', 'wa')):
                y, q = cond(m, ds, sub, 'year', c), cond(m, ds, sub, 'style', c); row += [f'{sg(y.d_mae)} {ci(y.d_mae_lo, y.d_mae_hi)}', acc(y.r)] if y is not None else ['--', '--']; row += [f'{sg(q.d_acc)} {ci(q.d_acc_lo, q.d_acc_hi)}'] if q is not None else ['--']
            L.append(' & '.join(row) + r' \\')
        if m == Q: L.append(r'\midrule')
    save('strict_wa', L)
MI5 = ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')
def models_table():
    """same relative depths in other sizes; change of year MAE"""
    L = []
    for g in (['Qwen3-VL-2B-Instruct', 'Qwen3-VL-4B-Instruct', Q, 'Qwen3-VL-32B-Instruct'], ['InternVL3-2B-hf', V]):
        for m in g:
            for ds, sub, lab in (('wd', 'common', 'Wikidata'), ('wa', 'wa', 'WikiArt')):
                n = cond(m, ds, sub, 'year', 'none'); st = cond(m, ds, sub, 'style', 'rm|time|three|1')
                if n is None: continue
                c = lambda x: (lambda r: sg(r.d_mae) if r is not None else '--')(cond(m, ds, sub, 'year', x)); rs = lambda w: [r.d_mae for r in (cond(m, ds, sub, 'year', f'mi|{d}|{w}|1') for d in MI5) if r is not None]; rng_ = lambda v: f'{sg(min(v))} to {sg(max(v))}' if len(v) == 5 else (sg(v[0]) + ' (1)' if len(v) == 1 else '--')
                L.append(' & '.join([short(m) if ds == 'wd' else '', lab, s1(n.mae), c('rm|time|three|1'), c('rm|pc1|three|1'), c('mt|pc2orth|three|1'), c('mt|randorth0|three|1'), sg(st.d_acc) if st is not None else '--', c('rm|time|w2|1'), rng_(rs('w2')), c('rm|time|densex|1'), rng_(rs('densex'))]) + r' \\')
        if g[0].startswith('Qwen'): L.append(r'\midrule')
    save('models', L)
def primary_table():
    """all six tests of the primary family and of the planned secondary family (matched control), with Holm-adjusted p"""
    L = []
    for fam, lab in (('primary', 'Against the orthogonal component (primary)'), ('time vs matched', 'Against the matched control (secondary)')):
        L.append(r'\multicolumn{7}{l}{\emph{%s}} \\' % lab)
        for out, on in (('year MAE', 'Year MAE'), ('style acc', 'Style accuracy')):
            for m, mn in ((Q, NM[Q]), (V, NM[V]), ('difference', 'Difference')):
                row = [on if m == Q else '', mn]
                for ds, sub in (('wd', 'common'), ('wa', 'wa')):
                    r = con(fam, out, m, ds, sub); row += [sg(r.est), ci(r.lo, r.hi), pv(r.p_holm)] if r is not None else ['--'] * 3
                L.append(' & '.join(row) + r' \\')
        if fam == 'primary': L.append(r'\midrule')
    save('primary', L)
def transfer_table():
    L = []
    for m in (Q, V):
        d = rd(f'transfer__{m}.csv'); d = d[d.r_own.notna()]; sp = rd('axis_spread.csv'); L.append(r'\multicolumn{10}{l}{\emph{%s}} \\' % NM[m])
        for q, n in (('year', 'Year'), ('style', 'Style'), (f'ab{T2}', '1773, A before'), (f'ab{T1}', '1907, A before'), ('copy', 'Copy')):
            g = d[d.question == q].set_index('layer'); u = sp[(sp.model == m) & (sp.question == q)].set_index('layer').sd; R = MODELS[m][2]; L.append(' & '.join([n] + [acc(g.r_own[x]) for x in R] + [acc(g.r_transfer[x]) for x in R] + [s1(u[x]) for x in R]) + r' \\')
        if m == Q: L.append(r'\midrule')
    save('transfer', L)
def confirm_table():
    """v10: window removal on held-out paintings"""
    cf = rd('confirm.csv'); L = []
    for sub, lab in (('held', 'All'), ('held_new', 'New'), ('held_strict', 'Strict')):
        for m in (Q, V):
            g = cf[(cf['sample'] == sub) & (cf.model == m)]; e = lambda k, n: g[(g.kind == k) & (g.name == n)].iloc[0]; c = g[(g.kind == 'increase') & g.name.str.startswith('mi|')].est; x = g[g.kind == 'time_minus_control']; x = x.loc[x.est.idxmin()]; u = e('increase', 'rm|time|w2|1')
            L.append(' & '.join([lab if m == Q else f'${int(g.n.iloc[0]):,}$'.replace(',', '{,}'), NM[m], s1(e('mae', 'none').est), f'{sg(u.est)} {ci(u.lo, u.hi, 0)}', f'{sg(c.min())} to {sg(c.max())}', f'{sg(x.est)} {ci(x.lo, x.hi, 0)}']) + r' \\')
    save('confirm', L)
def numbers():
    """in-text numbers as macros: \\n<Model><Condition><Field><Sample>, e.g. \\nQTimeDmae, \\nVPcAccWa"""
    CO = dict(None_='none', Time='rm|time|three|1', Half='rm|time|three|0.5', Mid='rm|time|mid|1', Dense='rm|time|dense|1', Pc='rm|pc1|three|1', Orth='rm|pc2orth|three|1', Match='mt|pc2orth|three|1', Period='rm|period|three|1', PerCtl='rm|pcP|three|1', Sty='rm|style|three|1', StyCtl='rm|pcS|three|1',
              Own='rmc|timeS|three|1', Qcen='rmq|time|three|1', OwnMatch='mtc|pc2orthS|three|1', OwnPeriod='rmc|periodS|three|1', OwnPerCtl='rmc|pcPS|three|1', Cross='rm|timeS|three|1', Img='ko|img|all', ImgFrom='ko|img|from1', ImgTime='kr|img|time', Quest='ko|post|middle', SiteA='rm|time|s1|1', SiteB='rm|time|s2|1', SiteC='rm|time|s3|1', WinA='rm|time|w1|1', WinB='rm|time|w2|1', WinC='rm|time|w3|1', WinBCtl='mi|pc2orth@1|w2|1', AllX='rm|time|densex|1', LastTok='pl|time|three|1', GenTok='pg|time|three|1', LastWin='pl|time|w2|1', GenWin='pg|time|w2|1', Within='rm|within|three|1')
    for m, t in ((Q, 'Q'), (V, 'V')):
        for n, c in CO.items():
            for ds, sub, sx in (('wd', 'common', ''), ('wd', 'strict', 'Str'), ('wa', 'wa', 'Wa'), ('wd', 'name_disjoint', 'Ext'), ('wd', 'mapped', 'Map'), ('wd', 'nox50', 'Nox')):
                k = f'{t}{n.strip("_")}'; r = cond(m, ds, sub, 'year', c)
                if r is not None and r.mae == r.mae: num(f'{k}Mae{sx}', s1(r.mae)); num(f'{k}Dmae{sx}', sg(r.d_mae)); num(f'{k}Umae{sx}', s1(abs(r.d_mae))); num(f'{k}DmaeCI{sx}', f'{s1(r.d_mae_lo)} to {s1(r.d_mae_hi)}'); num(f'{k}R{sx}', acc(r.r)); num(f'{k}Abs{sx}', s1(r.absshift)); num(f'{k}Const{sx}', s1(r.const_mae))
                r = cond(m, ds, sub, 'style', c)
                if r is not None and r.acc == r.acc: num(f'{k}Acc{sx}', acc(r.acc)); num(f'{k}Dacc{sx}', sg(r.d_acc)); num(f'{k}Uacc{sx}', s1(abs(r.d_acc))); num(f'{k}DaccCI{sx}', f'{s1(r.d_acc_lo)} to {s1(r.d_acc_hi)}'); num(f'{k}Chg{sx}', s1(r.changed)); num(f'{k}Per{sx}', sg(r['shift']))
        if FM is not None:
            for Th, tn in ((T1, 'A'), (T2, 'B')):
                for n, c in (('None', 'none'), ('Time', 'rm|time|three|1'), ('Pc', 'rm|pc1|three|1'), ('Dense', 'rm|time|dense|1')):
                    r = FM[(FM.model == m) & (FM.ds == 'wd') & (FM['sample'] == 'common') & (FM['T'] == Th) & (FM.cond == c)]
                    if len(r): r = r.iloc[0]; num(f'F{t}{n}Ab{tn}', f'{100 * r.ba_ab:.1f}'); num(f'F{t}{n}Yr{tn}', f'{100 * r.ba_year:.1f}'); num(f'F{t}{n}Auc{tn}', acc(r.auc_ab)); num(f'F{t}{n}Dis{tn}', f'{100 * r.order_disagree:.0f}')
                r = FC[(FC.model == m) & (FC.ds == 'wd') & (FC['sample'] == 'common') & (FC['T'] == Th) & (FC.contrast == 'format difference (year - A/B): rm|time|three|1 - none')]
                q_ = FC[(FC.model == m) & (FC.ds == 'wd') & (FC['sample'] == 'common') & (FC['T'] == Th) & (FC.contrast == 'format difference (year - A/B): rm|time|dense|1 - none')]
                if len(q_): q_ = q_.iloc[0]; num(f'F{t}DenseDiff{tn}', s1(100 * q_.est)); num(f'F{t}DenseDiffCI{tn}', f'{s1(100 * q_.lo)} to {s1(100 * q_.hi)}')
                if len(r): r = r.iloc[0]; num(f'F{t}Diff{tn}', s1(100 * r.est)); num(f'F{t}DiffCI{tn}', f'{s1(100 * r.lo)} to {s1(100 * r.hi)}')
            r = FM[(FM.model == m) & (FM.ds == 'wd') & (FM['sample'] == 'common') & (FM['T'] == 0)]
            if len(r): num(f'F{t}CopyMin', f'{100 * r.copy_exact.min():.1f}')
    sp = rd('axis_spread.csv')
    if sp is not None:
        for m, t in ((Q, 'Q'), (V, 'V')):
            for q, n in (('year', 'Year'), ('style', 'Style')): num(f'Spr{t}{n}', f"{sp[(sp.model == m) & (sp.question == q) & (sp.layer == MODELS[m][2][-1])].sd.iloc[0]:.0f}")
    for m, t in ((Q, 'Q'), (V, 'V')):                         # year probes at the tokens that write the first three digits
        f = A / f'digit_probes__{m}.csv'; d = pd.read_csv(f) if f.exists() else None
        for c, n in (('none', 'None'), ('time, three layers', 'Three'), ('time, window', 'Win'), ('matched control, window', 'Ctl')):
            e = d[d.cond == c] if d is not None else None; v = e[['ridge_mae', 'knn_mae']].values if e is not None else None
            for k, x in (('Min', v.min() if v is not None else None), ('Max', v.max() if v is not None else None), ('Ans', e.answer_mae.iloc[0] if e is not None else None)): num(f'Dig{t}{n}{k}', s1(x) if x is not None else r'\textbf{??}')
    wc = rd('window_contrasts.csv')
    if wc is not None:
        for sub, sx in (('common', ''), ('strict', 'Str')):
            for m, t in ((Q, 'Q'), (V, 'V')):
                for task, tn in (('year', 'Mae'), ('style', 'Acc')):
                    g = wc[(wc['sample'] == sub) & (wc.model == m) & (wc.task == task)]; a = g[g.control == 'mean'].iloc[0]; b = g[g.control != 'mean']; b = b.loc[b.est.idxmin() if task == 'year' else b.est.idxmax()]
                    for r, rn in ((a, 'Avg'), (b, 'Top')): sgn = 1 if task == 'year' else -1; num(f'W{t}{tn}{rn}{sx}', s1(sgn * r.est)); num(f'W{t}{tn}{rn}CI{sx}', f'{s1(r.lo)} to {s1(r.hi)}' if sgn == 1 else f'{s1(-r.hi)} to {s1(-r.lo)}')
    cf = rd('confirm.csv')
    if cf is not None:                                      # v10: held-out paintings
        for sub, sx in (('held', ''), ('held_new', 'New'), ('held_strict', 'Str')):
            for m, t in ((Q, 'Q'), (V, 'V')):
                g = cf[(cf['sample'] == sub) & (cf.model == m)]; u = g[(g.kind == 'increase') & (g.name == 'rm|time|w2|1')].iloc[0]; x = g[g.kind == 'time_minus_control']; x = x.loc[x.est.idxmin()]
                for r, rn in ((u, 'Umae'), (x, 'Top')): num(f'Held{t}{rn}{sx}', s1(r.est)); num(f'Held{t}{rn}CI{sx}', f'{s1(r.lo)} to {s1(r.hi)}')
    sc = rd('style_contrasts.csv')
    if sc is not None:
        for r in sc.itertuples(): sx = {'common': '', 'strict': 'Str', 'wa': 'Wa'}[r.sample]; k = f'Z{"Q" if r.model == Q else "V"}{r.name}{sx}'; num(k, s1(abs(r.est))); num(k + 'CI', f'{s1(-r.hi)} to {s1(-r.lo)}')
    for m, t in ((Q, 'Q'), (V, 'V')):                       # ranges over the five cumulatively matched control directions
        for w, wn in (('w2', 'Win'), ('densex', 'AllX')):
            for task, k, tn in (('year', 'd_mae', 'Mae'), ('style', 'd_acc', 'Acc')):
                for sub, sx in (('common', ''), ('strict', 'Str')):
                    v_ = [r[k] for r in (cond(m, 'wd', sub, task, f'mi|{d}|{w}|1') for d in MI5) if r is not None]
                    if len(v_) == 5: num(f'M{t}{wn}{tn}Min{sx}', sg(min(v_))); num(f'M{t}{wn}{tn}Max{sx}', sg(max(v_)))
    if K is not None:
        for ds, sub, sx in (('wd', 'common', ''), ('wd', 'strict', 'Str'), ('wa', 'wa', 'Wa')):
            for fam, fn in (('primary', 'Pri'), ('time vs PC1', 'VsPc'), ('time vs matched', 'Mat')):
                for out, on in (('year MAE', 'Mae'), ('style acc', 'Acc')):
                    for m, t in ((Q, 'Q'), (V, 'V'), ('difference', 'D')):
                        r = con(fam, out, m, ds, sub)
                        if r is not None: num(f'K{fn}{on}{t}{sx}', sg(r.est)); num(f'K{fn}{on}{t}U{sx}', s1(abs(r.est))); num(f'K{fn}{on}{t}CI{sx}', f'{s1(r.lo)} to {s1(r.hi)}'); num(f'K{fn}{on}{t}P{sx}', pv(r.p_holm) if r.p_holm == r.p_holm else pv(r.p))
    (TB / 'numbers.tex').write_text('% generated by scripts/20_assets.py\n' + ''.join(f'\\newcommand{{\\n{k}}}{{{v}}}\n' for k, v in NUM.items())); print('numbers', len(NUM))
if __name__ == '__main__':
    behavior_table(); state_table(); main_table('wd', 'common', 'main_wd'); main_table('wa', 'wa', 'main_wa'); main_table('wd', 'strict', 'main_strict'); site_table()
    full_table('wd', 'common', 'full_wd', ORDER); full_table('wa', 'wa', 'full_wa', ORDER); fig_main(); fig_format(); fig_axes(); fig_window(); fig_letter(); fig_matrix(); matrix_table(); models_table(); primary_table(); transfer_table(); strict_wa_table(); century_table(); confirm_table(); numbers()
