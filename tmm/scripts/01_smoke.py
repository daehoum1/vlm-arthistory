"""Checks of the cached engine against model.generate and the earlier hook implementation (small batches)."""
import sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
hub, nl, RL, mid, bs = MODELS[tag]; E = Engine(hub); assert len(E.layers) == nl
w = wikiart().iloc[::max(1, 1071 // n)].head(n); D = np.load(P / 'results/directions' / f'{tag}.npz', allow_pickle=True); fo = dict(zip(D['files'], D['fold']))
old = pd.concat([pd.read_json(P / 'results/intervene' / f'{tag}__{r}.jsonl', lines=True) for r in ['D6', 'D6c']]).drop_duplicates(['spec', 'file'], keep='last').set_index(['spec', 'file']).pred
g = lambda k, L, F: torch.tensor(np.stack([D[f'{k}|{f}|{L}'] for f in F]), device='cuda', dtype=torch.float32)
R = {}; bs = min(bs, 16); t0 = time.time()
for task in ['year', 'style']:
    for i in range(0, len(w), bs):
        b = w.iloc[i:i + bs]; F = [fo[f] for f in b.file]; inp, ns = E.prepare([WA_ROOT / p for p in b.path], TASKS[task])
        with torch.inference_mode():
            gen = E.model.generate(**inp.to('cuda'), max_new_tokens=24, do_sample=False)
        ref = E.proc.batch_decode(gen[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
        assert (inp['input_ids'][:, -ns:].cpu() == torch.tensor(E.suffix(TASKS[task]))).all(); inp2, n2 = E.prepare([WA_ROOT / p for p in b.path]); base = E.prefill_image(inp2, n2); st0 = E.ask(base, [TASKS['copy'].replace('{N}', '1234')] * len(b)); cp = E.run(st0)['text']; R.setdefault((task, 'copy ok'), []).extend('1234' in c for c in cp); st = E.ask(base, [TASKS[task]] * len(b)); E.diag_u = {L: dict(u=g('global', L, F), mu=g('mu', L, F)) for L in RL}
        op = lambda k, beta: {L: [dict(mode='remove', U=g(k, L, F)[:, None], mu=g('mu', L, F), beta=beta)] for L in RL}
        a = E.run(st, record=True); z0 = E.run(st, ops=op('global', 0.0)); r1 = E.run(st, ops=op('global', 1.0), record=True); pc = E.run(st, ops=op('pc2orth', 1.0)); a2 = E.run(st)
        for nm, tx, rf in [('none vs generate', a['text'], ref), ('beta0 vs none', z0['text'], a['text']), ('none repeated after hooks', a2['text'], a['text'])]:
            R.setdefault((task, nm), []).extend(x == y for x, y in zip(tx, rf))
        for nm, x, spec in [('none', a, f'none|{task}'), ('time removal', r1, f'remove|global|multi|1.0|lastgen|{task}'), ('pc2orth removal', pc, f'remove|pc2orth|multi|1.0|lastgen|{task}')]:
            for f, t in zip(b.file, x['text']):
                p, o = parse(task, t)[0], old.get((spec, f)); R.setdefault((task, nm + ': agree with earlier run'), []).append(str(p) == str(int(o) if task == 'year' and o == o and o is not None else o))
                if task == 'year' and p and o == o and o is not None: R.setdefault((task, nm + ': |dyear| vs earlier'), []).append(abs(p - o)); R.setdefault((task, nm + ': signed'), []).append(p - o)
        for L in RL:
            d0, d1 = a['diag'][L][:, 0], r1['diag'][L][:, 0]
            R.setdefault((task, f'L{L} |z| before'), []).extend(np.abs(d1[:, 0])); R.setdefault((task, f'L{L} |z| after removal'), []).extend(np.abs(d1[:, 1])); R.setdefault((task, f'L{L} |h|'), []).extend(d1[:, 3])
for k, v in R.items(): print(k, len(v), round(float(np.mean(v)), 4))
print('steps', a['diag'][RL[0]].shape, 'sec', round(time.time() - t0, 1), 'mem', round(torch.cuda.max_memory_allocated() / 1e9, 1))
