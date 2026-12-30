"""(v4b, exploratory) Label-free positive controls: first and second principal component of the states of each threshold and
copy question on WikiArt, with their mean.  -> results/directions/<tag>__Q.npz, keys pc1Q_<task>|ext|L, pc2Q_<task>|ext|L, muQ_<task>|ext|L"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tcommon import *; import torch
tag = sys.argv[1]; RL = MODELS[tag][2]; O = {}
for q in list(TASKS)[2:]:
    z = np.load(T / 'results/states' / f'{tag}__{q}.npz', allow_pickle=True); li = {int(L): i for i, L in enumerate(z['layers'])}; S = z['S']
    for L in RL:
        X = torch.tensor(S[:, li[L]].astype(np.float32), device='cuda'); mu = X.mean(0); X = X - mu; w, V = torch.linalg.eigh(X.T @ X / len(X))
        O[f'muQ_{q}|ext|{L}'] = mu.cpu().numpy(); O[f'pc1Q_{q}|ext|{L}'] = V[:, -1].cpu().numpy(); O[f'pc2Q_{q}|ext|{L}'] = V[:, -2].cpu().numpy(); print(tag, q, L, 'variance shares', (w[-2:].flip(0) / w.sum()).cpu().numpy().round(3), flush=True)
np.savez(T / 'results/directions' / f'{tag}__Q.npz', **O)
