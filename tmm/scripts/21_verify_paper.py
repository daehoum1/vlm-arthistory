"""Independent check of the printed numbers: plain loops over the raw JSON lines (no code shared with 10_stats/12_format/14_matrix),
compared with paper/tables/numbers.tex and the generated tables. Also checks missing conditions, duplicates and sample IDs."""
import gzip, json, re, sys, csv, collections
from pathlib import Path
T = Path(__file__).resolve().parents[1]; P = T.parent
sys.path.insert(0, str(P / 'scripts')); from common import parse_style
N = {m.group(1): m.group(2) for m in re.finditer(r'\\newcommand\{\\n(\w+)\}\{(.*)\}', (T / 'paper/tables/numbers.tex').read_text())}
val = lambda k: float(N[k].replace('$-$', '-').replace('+', ''))
wd = {}
aud = {r['file']: r for r in csv.DictReader(open(T / 'data/wd_artist_audit.csv'))}
for r in csv.DictReader(open(P / 'data/wd_sample.csv')):
    s, how = parse_style(r['movement']); wd[r['file']] = dict(year=float(r['year']), style=s if how == 'exact' else None, nd=r['artist_in_wikiart'] == 'False', q=r['artist_qid'], alias=aud[r['file']]['overlap_alias'] == 'True')
common = {f for f, r in wd.items() if r['nd'] and r['style']}; strict = {f for f in common if not wd[f]['alias'] and re.fullmatch(r'Q\d+', wd[f]['q'])}; nd = {f for f, r in wd.items() if r['nd']}
wa = {r['file']: dict(year=float(r['year']), style=r['style']) for r in csv.DictReader(open(P / 'data/rev_remove.csv'))}
raw = {}
def load(m, ds, t):
    if (m, ds, t) not in raw:
        d = collections.defaultdict(dict)
        f = T / f'results/raw/{m}__{ds}__{t}.jsonl'
        for l in (open(f) if f.exists() else gzip.open(str(f) + '.gz', 'rt')): r = json.loads(l); d[r['cond']][r['file']] = r
        raw[m, ds, t] = d
    return raw[m, ds, t]
M = {'Q': 'Qwen3-VL-8B-Instruct', 'V': 'InternVL3-8B-hf'}
C = dict(None_='none', Time='rm|time|three|1', Pc='rm|pc1|three|1', Orth='rm|pc2orth|three|1', Match='mt|pc2orth|three|1', Period='rm|period|three|1', Sty='rm|style|three|1', WinB='rm|time|w2|1', WinBCtl='mi|pc2orth@1|w2|1', SiteC='rm|time|s3|1', AllX='rm|time|densex|1', Img='ko|img|all', ImgTime='kr|img|time', Own='rmc|timeS|three|1', OwnPeriod='rmc|periodS|three|1', OwnPerCtl='rmc|pcPS|three|1', LastTok='pl|time|three|1', GenTok='pg|time|three|1', LastWin='pl|time|w2|1', GenWin='pg|time|w2|1', OwnMatch='mtc|pc2orthS|three|1', Mid='rm|time|mid|1')
bad = n = 0
def chk(k, v, tol):
    global bad, n
    if k not in N: return
    n += 1
    if abs(val(k) - v) > tol: bad += 1; print('MISMATCH', k, 'printed', N[k], 'recomputed', round(v, 4))
corr = lambda a, b: (lambda ma, mb: sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5)(sum(a) / len(a), sum(b) / len(b))
for t, m in M.items():
    for ds, S, gt, sx in (('wd', common, wd, ''), ('wd', strict, wd, 'Str'), ('wd', nd, wd, 'Ext'), ('wa', set(wa), wa, 'Wa')):
        Y, Z = load(m, ds, 'year'), load(m, ds, 'style')
        for c, name in C.items():
            c = c.strip('_')
            if name in Y and S <= set(Y[name]) and S <= set(Y['none']):
                ok = [f for f in S if Y[name][f]['pred'] is not None and Y['none'][f]['pred'] is not None]; e = [abs(Y[name][f]['pred'] - gt[f]['year']) for f in ok]; e0 = [abs(Y['none'][f]['pred'] - gt[f]['year']) for f in ok]
                chk(f'{t}{c}Mae{sx}', sum(e) / len(e), .051); chk(f'{t}{c}Dmae{sx}', (sum(e) - sum(e0)) / len(e), .051); chk(f'{t}{c}R{sx}', corr([Y[name][f]['pred'] for f in ok], [gt[f]['year'] for f in ok]), .00051)
            if name in Z and S <= set(Z[name]) and sx != 'Ext':
                a = sum(Z[name][f]['pred'] == gt[f]['style'] for f in S) / len(S); a0 = sum(Z['none'][f]['pred'] == gt[f]['style'] for f in S) / len(S); v = [f for f in S if Z[name][f]['pred'] and Z['none'][f]['pred']]
                chk(f'{t}{c}Acc{sx}', a, .00051); chk(f'{t}{c}Dacc{sx}', 100 * (a - a0), .051); chk(f'{t}{c}Chg{sx}', 100 * sum(Z[name][f]['pred'] != Z['none'][f]['pred'] for f in v) / len(v), .051)
    for T_, tn in ((1907, 'A'), (1773, 'B')):
        for c, name in (('None', 'none'), ('Time', 'rm|time|three|1'), ('Dense', 'rm|time|dense|1')):
            ab, ba, yr = load(m, 'wd', f'ab{T_}')[name], load(m, 'wd', f'ba{T_}')[name], load(m, 'wd', 'year')[name]; cls = {True: [], False: []}; cy = {True: [], False: []}
            for f in common: b = wd[f]['year'] < T_; cls[b].append(((ab[f]['pred'] == b) + (ba[f]['pred'] == b)) / 2); cy[b].append((yr[f]['pred'] < T_) == b)
            chk(f'F{t}{c}Ab{tn}', 50 * sum(sum(v) / len(v) for v in cls.values()), .051); chk(f'F{t}{c}Yr{tn}', 50 * sum(sum(v) / len(v) for v in cy.values()), .051)
for t, m in M.items():                                      # cross-removal matrix (window): r of the year, balanced accuracy of the A/B answers
    for src, k in (('none', 'None'), ('xw|year|w2|1', 'Year'), ('xw|style|w2|1', 'Style'), ('xw|copy|w2|1', 'Copy')):
        Y = load(m, 'wd', 'year')[src]; ok = [f for f in common if Y[f]['pred'] is not None]; chk(f'X{t}{k}Year', corr([Y[f]['pred'] for f in ok], [wd[f]['year'] for f in ok]), .00051)
    QS = [f'{o}{T_}' for T_ in (1907, 1773) for o in ('ab', 'ba')]
    def bal(q, cond):
        d = load(m, 'wd', q)[cond]; v = {True: [], False: []}
        for f in common: b = wd[f]['year'] < int(q[2:]); v[b].append(d[f]['pred'] == b)
        return .5 * sum(sum(x) / len(x) for x in v.values())
    chk(f'X{t}NoneBa', sum(bal(q, 'none') for q in QS) / 4, .00051); chk(f'X{t}SameBa', sum(bal(q, f'xw|{q}|w2|1') for q in QS) / 4, .00051); chk(f'X{t}OtherBa', sum(bal(q, f'xw|{r}|w2|1') for q in QS for r in QS if r != q) / 12, .00051)
    for w, wn in (('w2', 'Win'),):                          # range of the five window controls
        v = []
        for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1'): Y = load(m, 'wd', 'year'); a, b = Y[f'mi|{d}|{w}|1'], Y['none']; v.append(sum(abs(a[f]['pred'] - wd[f]['year']) - abs(b[f]['pred'] - wd[f]['year']) for f in common) / len(common))
        chk(f'M{t}{wn}MaeMin', min(v), .051); chk(f'M{t}{wn}MaeMax', max(v), .051)
known = {wd[f]['q'] for f in common}; held = {f for f in nd if f not in common}
for S, sx in ((held, ''), ({f for f in held if wd[f]['q'] not in known}, 'New'), ({f for f in held if not wd[f]['alias'] and re.fullmatch(r'Q\d+', wd[f]['q'])}, 'Str')):     # v10: held-out paintings
    for t, m in M.items():
        Y = load(m, 'wd', 'year'); mae = lambda c: (lambda e: sum(e) / len(e))([abs(Y[c][f]['pred'] - wd[f]['year']) for f in S if Y[c][f]['pred'] is not None]); w = mae('rm|time|w2|1')
        chk(f'Held{t}Umae{sx}', w - mae('none'), .051); chk(f'Held{t}Top{sx}', w - max(mae(f'mi|{d}|w2|1') for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')), .051)
print(f'{n} printed numbers checked, {bad} mismatches; samples: common {len(common)}, strict {len(strict)}, name-disjoint {len(nd)}, WikiArt {len(wa)}')
for (m, ds, t), d in raw.items():
    S = common if ds == 'wd' else set(wa); inc = [c for c, r in d.items() if not S <= set(r) and not (ds == 'wd' and t == 'style' and len(r) == 0)]
    if inc: print('incomplete', m, ds, t, inc[:5])
early = [f for f in common if wd[f]['year'] < 1700]; Y = load(M['Q'], 'wd', 'year')['rm|time|three|1']; print('Qwen, before 1700, dated 1800 or later after removal:', round(sum(Y[f]['pred'] >= 1800 for f in early) / len(early), 3), len(early), '; answers after 1800:', round(sum(Y[f]['pred'] > 1800 for f in early) / len(early), 3))
