"""Condition matrix with the cached engine.  usage: 04_run.py <tag> <dataset: wd|wa> <task,task,...> [set=main]
One JSON line per (condition, painting) in results/raw/<tag>__<dataset>__<task>.jsonl; finished pairs are skipped.
Fields: cond, file, answer, pred, parse, fl (first-step log-prob. of A/B), d = {layer: [z before, z after, |delta|, |h|]}
at the last prompt token (z = centered projection on the time direction) and g = the same averaged over generated tokens."""
import os, sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
from concurrent.futures import ThreadPoolExecutor
MAXC = {'Qwen3-VL-8B-Instruct': 10, 'InternVL3-8B-hf': 8, 'Qwen3-VL-2B-Instruct': 10, 'Qwen3-VL-4B-Instruct': 10, 'Qwen3-VL-32B-Instruct': 8, 'InternVL3-2B-hf': 10, 'InternVL3-14B-hf': 6, 'InternVL3-38B-hf': 6}   # conditions per batch
def conditions(task, which):
    if which == 'xq':          # v3, exploratory: directions of the style question (suffix S; op names ending in c use its own center)
        if task == 'year': return ['none', 'rm|timeS|three|1', 'rm|pc1S|three|1', 'rm|periodS|three|1']
        return ['none'] + [f'rmc|{k}|three|1' for k in ('timeS', 'pc1S', 'pc2orthS', 'periodS', 'pcPS')] + ['rmc|timeS|mid|1', 'mtc|pc2orthS|three|1'] + [f'addc|{k}|mid|{a:g}' for k in ('timeS', 'pc2orthS') for a in (-.3, -.05, .05, .3)]
    if which in ('win2', 'win3'):      # v8: controls in five directions, single-layer controls, style question, token positions
        MI = ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')
        if which == 'win3': return ['none'] + [f'rm|time|{w}|1' for w in ('w2', 'densex')] + [f'mi|{d}|{w}|1' for w in ('w2', 'densex') for d in MI]
        return ['none'] + [f'rm|time|{w}|1' for w in ('s1', 's2', 's3', 'w1', 'w2', 'w3', 'densex')] + [f'mi|pc2orth@1|{w}|1' for w in ('s1', 's2', 's3', 'w1', 'w3')] + [f'mi|{d}|{w}|1' for w in ('w2', 'densex') for d in MI] + [f'{p_}|time|{w}|1' for p_ in ('pl', 'pg') for w in ('three', 'w2')]
    if which == 'confirm':     # v10, fixed before any window result on the held-out paintings (config/experiments_v10_confirm.yaml)
        return ['none', 'rm|time|w2|1'] + [f'mi|{d}|w2|1' for d in ('pc2orth@0', 'pc2orth@1', 'pc2orth@2', 'randorth0@1', 'randorth1@1')]
    if which == 'win':         # v6, exploratory: when is the axis read?
        W_ = ('s1', 's2', 's3', 'w1', 'w2', 'w3', 'w12', 'w23'); return ['none'] + [f'rm|time|{w}|1' for w in W_] + [f'mi|pc2orth@1|{w}|1' for w in ('w1', 'w2', 'w3', 'w12', 'w23')]
    if which == 'matw': return ['none'] + [f'xw|{q}|w2|1' for q in TASKS]     # v7, exploratory
    if which == 'mat': return ['none'] + [f'xm|{q}|three|1' for q in TASKS]      # v5, exploratory: axis of question q removed under this question
    if which == 'mx':          # v4, exploratory
        c = ['none', 'rm|time|three|1', 'rm|time|dense|1', 'rm|time|densex|1', 'rm|time|last|1'] + [f'mi|pc2orth@{i}|{w}|1' for w in ('three', 'dense', 'densex') for i in range(3)]
        return c if task in ('year', 'style') else ['none', 'rm|time|densex|1', 'mi|pc2orth@0|densex|1', 'rmo|pc1Q|three|1', 'rmo|pc2Q|three|1']
    rm = lambda k, w='three', b=1.0: f'rm|{k}|{w}|{b:g}'; ad = lambda k, a: f'add|{k}|mid|{a:g}'
    mt = lambda k, w='three': f'mt|{k}|{w}|1'
    core = ['none', rm('time'), rm('pc2orth'), rm('pc1'), rm('time', 'mid'), mt('pc2orth'), mt('randorth0')]
    if task not in ('year', 'style'):
        if which == 'lite': return core
        return core + [rm('time', 'three', .5), rm('shuf0'), rm('randorth0'), rm('time', 'dense'), rm('pc2orth', 'dense'), rm('period'), rm('pcP'), 'rmq|time|three|1', 'rmq|pc1|three|1']
    if which == 'lite': return core + [rm('time', 'three', .5), rm('shuf0'), rm('randorth0'), rm('time', 'dense'), mt('pc2orth', 'dense')] + [ad('time', a) for a in (-.3, -.05, .05, .3)]
    if which == 'yearonly': return core + [rm('time', 'three', .5), rm('shuf0'), rm('shuf1'), rm('shuf2')]
    c = core + [rm('time', 'three', .5), rm('pc2orth', 'mid'), rm('pc1', 'mid')] + [rm(f'shuf{s}') for s in range(3)] + [rm(f'randorth{k}') for k in range(5)]
    c += [rm(k) for k in ('within', 'between', 'shufws', 'period', 'pcP', 'style', 'pcS')] + [rm(k, 'dense') for k in ('time', 'pc2orth', 'pc1')]
    c += [ad(k, s * a) for k in ('time', 'pc2orth', 'pc1') for a in (.05, .3) for s in (-1, 1)] + [ad('time', s * a) for a in (.1, .15) for s in (-1, 1)]
    c += [mt('randorth1'), mt('randorth2'), mt('rand0'), mt('rand1'), mt('pc2orth', 'mid'), mt('pc2orth', 'dense')]
    if task == 'style': c += ['rmq|time|three|1', 'rmq|pc1|three|1', 'rmq|time|dense|1']
    if which == 'main': c += [f'ko|{a}|{w}' for a in ('img', 'post') for w in ('all', 'early', 'middle', 'late')] + ['kr|img|time', 'ko|img|from1']
    return c
def main(tag, ds, tasks, which='main'):
    hub, nl, RL, mid, bs = MODELS[tag]; bs = int(os.environ.get('TMM_BS', bs)); MAXC[tag] = int(os.environ.get('TMM_MAXC', MAXC[tag])); D = np.load(T / 'results/directions' / f'{tag}.npz', allow_pickle=True)
    fS = T / 'results/directions' / f'{tag}__S.npz'; D = dict(D.items()); D.update(dict(np.load(fS).items()) if fS.exists() else {})
    dense = list(range(RL[0], nl)); LS = dict(three=RL, mid=[mid], dense=dense, densex=dense[:-1], last=[nl - 1], s1=RL[:1], s2=RL[1:2], s3=RL[2:], w1=list(range(RL[0], RL[1])), w2=list(range(RL[1], RL[2])), w3=list(range(RL[2], nl - 1)), w12=list(range(RL[0], RL[2])), w23=list(range(RL[1], nl - 1))); fQ = T / 'results/directions' / f'{tag}__Q.npz'; D.update(dict(np.load(fQ).items()) if fQ.exists() else {}); fW = T / 'results/directions' / f'{tag}__W.npz'; D.update(dict(np.load(fW).items()) if fW.exists() else {})
    need = {}
    fold = dict(zip(D['files'], D['fold'])); cache = {}
    def v(k, L, F):
        key = (k, L, tuple(F))
        if key not in cache: cache[key] = torch.tensor(np.stack([D[f'{k}|{f}|{L}'] for f in F]), device='cuda', dtype=torch.float32)
        return cache[key]
    def ops(cond, task, F):
        k = cond.split('|')
        if k[0] in ('none', 'ko'): return None
        if k[0] == 'kr': k = ['rm', 'time', 'three', '1']
        if k[0] in ('pl', 'pg'): k[0] = 'rm'
        d, w, x = k[1], k[2], float(k[3])
        if k[0] == 'add': return {L: [dict(mode='add', v=x * v('nbar', L, F)[:, None] * v(d, L, F))] for L in LS[w]}
        if k[0] == 'addc': return {L: [dict(mode='add', v=x * v('nbar_style', L, F)[:, None] * v(d, L, F))] for L in LS[w]}
        if k[0] == 'mtc': return {L: [dict(mode='match', u=v('timeS', L, F), v=v(d, L, F), mu=v('muS', L, F), beta=x)] for L in LS[w]}
        if k[0] == 'rmc': return {L: [dict(mode='remove', U=(v(d, L, F)[:, None] if v(d, L, F).ndim == 2 else v(d, L, F)), mu=v('muS', L, F), beta=x)] for L in LS[w]}
        cen = f'mu_{task}' if (k[0] == 'rmq' or d in ('style', 'pcS')) and task != 'year' else 'mu'
        if k[0] == 'mi':                                    # one fixed direction (orthogonal PC of site i), re-orthogonalized to u at every layer
            b_, i = d.split('@'); v0 = v(b_, RL[int(i)], F); o = {}
            for L in LS[w]: u = v('time', L, F); vv = v0 - (v0 * u).sum(-1, keepdim=True) * u; o[L] = [dict(mode='inc', u=u, v=vv / vv.norm(dim=-1, keepdim=True), mu=v('mu', L, F))]
            return o
        if k[0] == 'xw': return {L: [dict(mode='remove', U=v(f'pc1W_{d}', L, F)[:, None], mu=v(f'muW_{task}', L, F), beta=x)] for L in LS[w]}
        if k[0] == 'xm':
            src = {'year': 'pc1', 'style': 'pc1S'}.get(d, f'pc1Q_{d}'); cn = {'year': 'mu', 'style': 'muS'}.get(task, f'muQ_{task}'); return {L: [dict(mode='remove', U=v(src, L, F)[:, None], mu=v(cn, L, F), beta=x)] for L in LS[w]}
        if k[0] == 'rmo': return {L: [dict(mode='remove', U=v(f'{d}_{task}', L, F)[:, None], mu=v(f'muQ_{task}', L, F), beta=x)] for L in LS[w]}
        if k[0] == 'mt': return {L: [dict(mode='match', u=v('time', L, F), v=v(d, L, F), mu=v('mu', L, F), beta=x)] for L in LS[w]}
        o = {}
        for L in LS[w]:
            U = v(d, L, F); U = U[:, None] if U.ndim == 2 else U; o[L] = [dict(mode='remove', U=U, mu=v(cen, L, F), beta=x)]
        return o
    def ko(cond, st):
        k = cond.split('|')
        if k[0] not in ('ko', 'kr'): return None
        th = [round(nl * i / 3) for i in range(4)]
        layers = set(dense if k[0] == 'kr' or k[2] == 'from1' else dict(all=range(nl), early=range(th[0], th[1]), middle=range(th[1], th[2]), late=range(th[2], th[3]))[k[2]])
        return dict(layers=layers, mask=st['img'] if k[1] == 'img' else st['post'])
    E = Engine(hub); lab = [E.proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in 'AB']
    data = wikidata() if ds == 'wd' else wikiart('rev_remove'); root = WD_ROOT if ds == 'wd' else WA_ROOT
    TK = []                                                 # (task, conditions, files wanted, finished pairs, output)
    for t in tasks:
        task, _, sub = t.partition(':'); df = data if ds == 'wa' or sub == 'all' else data[data[sub or 'common']]
        cs = conditions(task, which); out = T / 'results/raw' / f'{tag}__{ds}__{task}.jsonl'; done = set()
        if out.exists(): done = {(r['cond'], r['file']) for r in map(json.loads, out.open())}
        TK.append((task, cs, {f for f in df.file if any((c, f) not in done for c in cs)}, done, out))
    for task, cs, *_ in TK:                                  # preflight: every vector needed by every condition must exist
        for c in cs:
            if ds == 'wd': ops(c, task, ['ext'])
            else: ops(c, task, [0, 4])
    cache.clear()
    want = set().union(*[k[2] for k in TK]); df = data[data.file.isin(want)]; rows = [df.iloc[i:i + bs] for i in range(0, len(df), bs)]
    print(tag, ds, {k[0]: (len(k[2]), len(k[1])) for k in TK}, len(rows), 'batches', flush=True); t0 = time.time()
    merged = {}; FO = {k[0]: k[4].open('a') for k in TK}; prep = lambda b: E.prepare([root / p for p in b.path])
    with ThreadPoolExecutor(3) as ex:
        q = [ex.submit(prep, b) for b in rows[:5]]; nxt = 5
        for i, b in enumerate(rows):
            base = E.prefill_image(*q.pop(0).result())
            if nxt < len(rows): q.append(ex.submit(prep, rows[nxt])); nxt += 1
            F = ['ext'] if ds == 'wd' else [int(fold[f]) for f in b.file]
            if ds != 'wd': cache.clear()
            E.diag_u = {L: dict(u=v('time', L, F), mu=v('mu', L, F)) for L in RL}
            for task, cs, files, done, _ in TK:
                if not any(f in files for f in b.file): continue
                st = E.ask(base, [TASKS[task].replace('{N}', str(n)) for n in b.copy_n]); fo = FO[task]
                todo = [c for c in cs if not all((c, f) in done or f not in files for f in b.file)]; big = {'period', 'pcP', 'style', 'pcS', 'periodS', 'pcPS'}
                kind = lambda c: 3 if c[:3] == 'pl|' else 4 if c[:3] == 'pg|' else 2 if c[:2] in ('ko', 'kr') else int(c.split('|')[1] in big if '|' in c else 0); G = MAXC[tag]; ch = []
                for z in (0, 1, 2, 3, 4): g_ = [c for c in todo if kind(c) == z]; ch += [g_[x:x + G] for x in range(0, len(g_), G)]
                ts = E.tile(st, G) if todo else None
                for cc in ch:
                    full = cc + ['none'] * (G - len(cc)); key = (task, tuple(full))
                    if ds != 'wd' or key not in merged: merged[key] = E.merge([ops(c, task, F) for c in full])
                    kos = [ko(c, st) for c in full]; R_ = E.run_multi(ts, merged[key], ko=kos if any(kos) else None, first_logits=lab if task[:2] in ('ab', 'ba') else None, pos={'pl|': 'last', 'pg|': 'gen'}.get(cc[0][:3], 'both'))
                    if ds != 'wd': merged.clear()
                    for c, r in zip(cc, R_):
                        for j, (f, a) in enumerate(zip(b.file, r['text'])):
                            if f not in files or (c, f) in done: continue
                            p, s = parse(task, a); g = lambda x: [float(f'{y:.4g}') for y in x]
                            o = dict(cond=c, file=f, answer=a.strip(), pred=p, parse=s, d={str(L): g(r['diag'][L][j, 0]) for L in RL if L in r['diag']})
                            if r['diag'][RL[0]].shape[1] > 1: o['g'] = {str(L): g(np.abs(r['diag'][L][j, 1:]).mean(0)) for L in RL}
                            if r['first'] is not None: o['fl'] = g(r['first'][j])
                            fo.write(json.dumps(o, ensure_ascii=False) + '\n')
                del ts
                fo.flush()
            del base
            if i % 5 == 0: print(i + 1, '/', len(rows), round(time.time() - t0), 's', flush=True)
    print('DONE', tag, ds, tasks, round(time.time() - t0), 's', flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3].split(','), *(sys.argv[4:5]))
