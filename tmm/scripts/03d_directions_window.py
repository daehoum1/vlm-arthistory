"""(v7, exploratory) First principal component and mean of the states of every question at each layer of the window between the second
and the third removal layer (WikiArt, no labels). -> results/directions/<tag>__W.npz, keys pc1W_<q>|ext|L, muW_<q>|ext|L"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
tag = sys.argv[1]; nl, RL = MODELS[tag][1], MODELS[tag][2]; O = {}
for q in TASKS:
    if q == 'year': S = np.load(P / 'results/hidden' / f'{tag}.npz', allow_pickle=True)['last']; li = {L: L + 1 for L in range(nl)}
    else: z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); S = z['S']; li = {int(L): i for i, L in enumerate(z['layers'])}
    for L in range(RL[1], RL[2]):
        X = torch.tensor(S[:, li[L]].astype(np.float32), device='cuda'); mu = X.mean(0); X = X - mu; v = torch.nn.functional.normalize(X[0], dim=0)
        for _ in range(300): v = torch.nn.functional.normalize(X.T @ (X @ v), dim=0)
        O[f'muW_{q}|ext|{L}'] = mu.cpu().numpy(); O[f'pc1W_{q}|ext|{L}'] = v.cpu().numpy()
    print(tag, q, flush=True)
np.savez(T / 'results/directions' / f'{tag}__W.npz', **O)
