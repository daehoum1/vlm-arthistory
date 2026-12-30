"""Last-prompt-token states on the 5,580 WikiArt images for every question (no intervention), one image prefill per batch.
usage: 02_states.py <tag> [tasks]   Saves results/states/<tag>__<task>.npz with S [N, n_saved, d] (float16), layers, files.
All decoder layers are kept for the style question (and for the year question if no earlier file exists), the removal
layers and all later ones for the other questions."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; from engine import Engine; import torch
from concurrent.futures import ThreadPoolExecutor
def extract(E, tag, tasks):
    od = T / 'results' / 'states'; od.mkdir(exist_ok=True); tasks = [t for t in tasks if not (od / f'{tag}__{t}.npz').exists()]
    if not tasks: print('nothing to do'); return
    ev = wikiart('eval_sample'); bs, nl, RL = MODELS[tag][4], len(E.layers), MODELS[tag][2]; E.diag_u = {}
    keep = {t: list(range(nl)) if t in ('style', 'year') else list(range(RL[0], nl)) for t in tasks}
    rows = [ev.iloc[i:i + bs] for i in range(0, len(ev), bs)]; prep = lambda b: E.prepare([WA_ROOT / p for p in b.path]); S = {t: [] for t in tasks}; t0 = time.time()
    with ThreadPoolExecutor(3) as ex:
        q = [ex.submit(prep, b) for b in rows[:6]]; k = 6
        for i, b in enumerate(rows):
            base = E.prefill_image(*q.pop(0).result())
            if k < len(rows): q.append(ex.submit(prep, rows[k])); k += 1
            for t in tasks:
                r = E.run(E.ask(base, [TASKS[t].replace('{N}', str(n)) for n in b.copy_n]), decode=False, states=True)
                S[t].append(torch.stack([r['states'][L] for L in keep[t]], 1).half().cpu().numpy())
            del base
            if i % 20 == 0: print(tag, i, len(rows), round(time.time() - t0), 's', flush=True)
    for t in tasks: np.savez(od / f'{tag}__{t}.npz', S=np.concatenate(S[t]), layers=np.array(keep[t]), files=ev.file.values); print('saved', t, flush=True)
if __name__ == '__main__':
    tag = sys.argv[1]; have = (P / 'results/hidden' / f'{tag}.npz').exists()
    extract(Engine(MODELS[tag][0]), tag, sys.argv[2].split(',') if len(sys.argv) > 2 else [t for t in TASKS if t != 'year' or not have])
