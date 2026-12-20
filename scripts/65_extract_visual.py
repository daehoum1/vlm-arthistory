"""Revision 1 (R1.7): richer read-outs of visual information.
For each eval image (year prompt, one forward pass):
  LM layers (image-token positions): max-pooled and std-pooled hidden states at every layer (mean is in results/hidden)
  Vision encoder blocks: mean- and max-pooled patch states at every block (Qwen3-VL: packed patches split per image by
  image_grid_thw; InternVL3: batch of one image, all tiles pooled together)
Output: results/hidden/<tag>__visual.npz
"""
import os
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.modules['torchaudio'] = None
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
sys.path.insert(0, str(Path(__file__).parent))
from common import PROMPTS
ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    tag = a.model.split('/')[-1]; qwen = 'Qwen' in a.model
    df = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    if a.limit: df = df.head(a.limit)
    if not qwen: a.batch = 1
    pkw = dict(max_pixels=448 * 448, min_pixels=128 * 28 * 28) if qwen else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw); proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    img_tok = getattr(model.config, 'image_token_id', None) or getattr(model.config, 'image_token_index', None)
    blocks = model.model.visual.blocks if qwen else model.model.vision_tower.encoder.layer
    cur = {}
    def mk(i):
        def hook(mod, inp, out):
            h = (out[0] if isinstance(out, tuple) else out).float()
            if qwen:
                sizes = cur['sizes']; segs = torch.split(h, sizes, dim=0)
                cur.setdefault('vm', {})[i] = torch.stack([s.mean(0) for s in segs]).cpu()
                cur.setdefault('vx', {})[i] = torch.stack([s.max(0).values for s in segs]).cpu()
            else:
                hh = h.reshape(-1, h.shape[-1])
                cur.setdefault('vm', {})[i] = hh.mean(0, keepdim=True).cpu(); cur.setdefault('vx', {})[i] = hh.max(0).values[None].cpu()
        return hook
    for i, b in enumerate(blocks): b.register_forward_hook(mk(i))
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS['year']}]}]
    prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
    LX, LS, VM, VX = [], [], [], []
    rows = df.to_dict('records')
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]
        ims = [Image.open(WA / r['path']).convert('RGB') for r in b]
        inp = proc(text=[prompt] * len(b), images=ims, return_tensors='pt', padding=True).to('cuda')
        if qwen: cur['sizes'] = [int(t * h * w) for t, h, w in inp['image_grid_thw'].tolist()]
        with torch.inference_mode():
            hs = model(**inp, output_hidden_states=True).hidden_states
        m = (inp['input_ids'] == img_tok)
        lx, ls = [], []
        for H in hs:
            H = H.float(); mm = m[..., None]
            lx.append(torch.where(mm, H, torch.full_like(H, -1e9)).max(1).values)
            mu = (H * mm).sum(1) / mm.sum(1); var = (((H - mu[:, None]) ** 2) * mm).sum(1) / mm.sum(1)
            ls.append(var.sqrt())
        LX.append(torch.stack(lx, 1).cpu().numpy().astype(np.float16)); LS.append(torch.stack(ls, 1).cpu().numpy().astype(np.float16))
        VM.append(torch.stack([cur['vm'][k] for k in sorted(cur['vm'])], 1).numpy().astype(np.float16))
        VX.append(torch.stack([cur['vx'][k] for k in sorted(cur['vx'])], 1).numpy().astype(np.float16))
        cur.clear()
        if i % 400 == 0: print(i, len(rows), flush=True)
    np.savez(ROOT / 'results' / 'hidden' / f"{tag}__visual{'_test' if a.limit else ''}.npz", lm_max=np.concatenate(LX),
             lm_std=np.concatenate(LS), vis_mean=np.concatenate(VM), vis_max=np.concatenate(VX), files=df.file.values)
    print('saved')

if __name__ == '__main__':
    main()
