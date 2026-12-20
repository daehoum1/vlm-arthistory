"""Extract per-layer hidden states for the eval sample (RQ4).

For each image, one forward pass with the YEAR prompt (no generation). Saved per layer (fp16):
  last  : hidden state of the last prompt token (where the answer is decided)
  img   : mean over image-token positions (layer 0 = projected vision-encoder output)
Output: results/hidden/<model_tag>.npz  (last [N,L+1,d], img [N,L+1,d], files [N])
"""
import os
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.modules['torchaudio'] = None  # broken torchaudio in this env
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from common import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-pixels', type=int, default=448 * 448)
    a = ap.parse_args()

    df = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    if a.limit:
        df = df.head(a.limit)
    pkw = dict(max_pixels=a.max_pixels, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw)
    proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    img_tok = getattr(model.config, 'image_token_id', None) or getattr(model.config, 'image_token_index', None)
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS['year']}]}]
    prompt = proc.apply_chat_template(msg, add_generation_prompt=True)

    last, img = [], []
    rows = df.to_dict('records')
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]
        ims = [Image.open(WA / r['path']).convert('RGB') for r in b]
        inp = proc(text=[prompt] * len(b), images=ims, return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            hs = model(**inp, output_hidden_states=True).hidden_states  # tuple L+1 of [B,T,d]
        H = torch.stack(hs, 1)  # [B, L+1, T, d]
        last.append(H[:, :, -1].float().cpu().numpy().astype(np.float16))
        m = (inp['input_ids'] == img_tok).unsqueeze(1).unsqueeze(-1).to(H.dtype)  # [B,1,T,1]
        img.append(((H * m).sum(2) / m.sum(2).clamp(min=1)).float().cpu().numpy().astype(np.float16))
        print(f'{i + len(b)}/{len(rows)}', flush=True)
    out = ROOT / 'results' / 'hidden' / f"{a.model.split('/')[-1]}{'_test' if a.limit else ''}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, last=np.concatenate(last), img=np.concatenate(img), files=df.file.values)
    print('saved', out, np.concatenate(last).shape)

if __name__ == '__main__':
    main()
