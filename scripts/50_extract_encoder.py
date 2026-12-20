"""Supervised baseline features (Schneider & Bell-style): frozen encoder embeddings for ALL dated WikiArt images.
Output: results/enc/<name>.npz (X [N,d] fp16 L2-normalised image embedding, files)
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch, open_clip
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
MODELS = {'siglip_so400m': ('ViT-SO400M-14-SigLIP-384', 'webli'), 'clip_l14': ('ViT-L-14', 'openai')}

class DS(Dataset):
    def __init__(self, paths, tf): self.p, self.tf = paths, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(WA / self.p[i]).convert('RGB'))

def main(name):
    m = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    m = m[m.year.notna()].reset_index(drop=True)
    mn, pt = MODELS[name]
    model, _, tf = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); model.eval()
    paths = m.path.tolist(); out = []
    load = lambda p: tf(Image.open(WA / p).convert('RGB'))
    with ThreadPoolExecutor(20) as ex, torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(paths), 128):
            x = torch.stack(list(ex.map(load, paths[i:i + 128])))  # /dev/shm is 64 MB: threads, not workers
            out.append(torch.nn.functional.normalize(model.encode_image(x.cuda()).float(), dim=-1).cpu().numpy().astype(np.float16))
            if i % 6400 == 0: print(i, len(paths), flush=True)
    o = ROOT / 'results' / 'enc' / f'{name}.npz'; o.parent.mkdir(exist_ok=True, parents=True)
    np.savez(o, X=np.concatenate(out), files=m.file.values); print('saved', o)

if __name__ == '__main__':
    main(sys.argv[1])
