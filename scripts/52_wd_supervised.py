"""Cross-source supervised baseline: SigLIP-SO400M kNN-20 / ridge trained on ALL dated WikiArt images,
tested on the Wikidata/Commons sample (data/wd_sample.csv; no WikiArt image, max cosine to WikiArt < 0.92).
Output: results/wd_supervised.csv and results/enc/wd_siglip_pred.npz
"""
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch, open_clip
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
P31 = import_module('31_probe')
ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get('WIKIDATA_IMAGES', Path(__file__).resolve().parents[1] / 'images' / 'wikidata'))

wd = pd.read_csv(ROOT / 'data' / 'wd_sample.csv')
model, _, tf = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP-384', pretrained='webli', device='cuda'); model.eval()
out = []
with ThreadPoolExecutor(16) as ex, torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
    for i in range(0, len(wd), 128):
        x = torch.stack(list(ex.map(lambda p: tf(Image.open(R / p).convert('RGB')), wd.path[i:i + 128])))
        out.append(torch.nn.functional.normalize(model.encode_image(x.cuda()).float(), dim=-1))
Xte = torch.cat(out)
z = np.load(ROOT / 'results' / 'enc' / 'siglip_so400m.npz', allow_pickle=True)
meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet').set_index('file').loc[z['files']]
ytr = meta.year.values.astype(float); Xtr = torch.tensor(z['X'].astype(np.float32), device='cuda')
knn = np.median(ytr[(Xte @ torch.nn.functional.normalize(Xtr, dim=1).T).topk(20, dim=1).indices.cpu().numpy()], 1)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
rid = P31.ridge_loo((Xtr - mu) / sd, torch.tensor(ytr[:, None], dtype=torch.float32, device='cuda'), (Xte - mu) / sd)[:, 0].cpu().numpy()
y = wd.year.values
rows = []
for name, p in [('global median (WikiArt)', np.full(len(y), np.median(ytr))), ('SigLIP ridge', rid), ('SigLIP kNN-20', knn)]:
    e = np.abs(p - y)
    rows.append(dict(method=name, mae=e.mean(), medae=np.median(e), within10=(e <= 10).mean(), within25=(e <= 25).mean()))
pd.DataFrame(rows).round(3).to_csv(ROOT / 'results' / 'wd_supervised.csv', index=False)
np.savez(ROOT / 'results' / 'enc' / 'wd_siglip_pred.npz', files=wd.file.values, knn=knn, ridge=rid, X=Xte.cpu().numpy().astype(np.float16))
print(pd.DataFrame(rows).round(3).to_string())
