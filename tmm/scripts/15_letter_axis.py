"""Does the leading axis of the threshold questions encode the period or the answer letter?  Signed cosine between the year
covariance directions of the two letter orders (same T): +1 = same period axis, -1 = letter axis. -> results/agg/letter_axis.csv"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *
out = []
for tag in ('Qwen3-VL-8B-Instruct', 'InternVL3-8B-hf'):
    ev = pd.read_csv(P / 'data/eval_sample.csv').set_index('file'); C = {}
    for q in (f'ab{T1}', f'ba{T1}', f'ab{T2}', f'ba{T2}'):
        z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); li = {int(L): i for i, L in enumerate(z['layers'])}; y = ev.year.loc[z['files']].values.astype(float); yc = y - y.mean(); S = z['S']
        for L in range(MODELS[tag][2][0], MODELS[tag][1]): X = S[:, li[L]].astype(np.float32); c = yc @ (X - X.mean(0)); C[q, L] = c / np.linalg.norm(c)
        del S, z
    for L in sorted({l for _, l in C}):
        out.append(dict(model=tag, layer=L, order1907=float(C[f'ab{T1}', L] @ C[f'ba{T1}', L]), order1773=float(C[f'ab{T2}', L] @ C[f'ba{T2}', L]), T_ab=float(C[f'ab{T1}', L] @ C[f'ab{T2}', L]), T_ba=float(C[f'ba{T1}', L] @ C[f'ba{T2}', L]))); print(out[-1], flush=True)
pd.DataFrame(out).to_csv(T / 'results/agg/letter_axis.csv', index=False)
