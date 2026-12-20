"""RQ6: teacher-forced log-probabilities of all 27 style options (style prompt).

For each image, 27 sequences (prompt + option name) are scored; we store the summed
log-prob of the option tokens. Output: results/scores/<tag>.npz (logp [N,27], ntok [27], files)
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
from common import PROMPTS, STYLE_NAMES

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
KEYS = list(STYLE_NAMES)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--imgs', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-pixels', type=int, default=448 * 448)
    ap.add_argument('--sample', default='eval_sample')
    ap.add_argument('--root', default=str(WA))
    a = ap.parse_args()
    df = pd.read_csv(ROOT / 'data' / f'{a.sample}.csv')
    if a.limit:
        df = df.head(a.limit)
    pkw = dict(max_pixels=a.max_pixels, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw)
    proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS['style']}]}]
    prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
    ans = [proc.tokenizer(STYLE_NAMES[k], add_special_tokens=False)['input_ids'] for k in KEYS]
    ntok = np.array([len(t) for t in ans])
    texts = [prompt + STYLE_NAMES[k] for k in KEYS]
    out = []
    rows = df.to_dict('records')
    for i in range(0, len(rows), a.imgs):
        b = rows[i:i + a.imgs]
        ims = [Image.open(Path(a.root) / r['path']).convert('RGB') for r in b]
        inp = proc(text=texts * len(b), images=[im for im in ims for _ in KEYS], return_tensors='pt',
                   padding=True).to('cuda')
        K = int(ntok.max()) + 1
        with torch.inference_mode():
            lp = model(**inp, logits_to_keep=K).logits.float().log_softmax(-1)  # [B', K, V]
        ids = inp['input_ids'][:, -K:]
        res = np.zeros(len(b) * len(KEYS))
        for j in range(ids.shape[0]):
            k = j % len(KEYS); n = len(ans[k])
            tgt = ids[j, K - n:]
            assert tgt.tolist() == ans[k], (tgt.tolist(), ans[k])
            res[j] = lp[j, K - n - 1:K - 1].gather(-1, tgt[:, None]).sum().item()
        out.append(res.reshape(len(b), len(KEYS)))
        if i % 200 == 0:
            print(f'{i + len(b)}/{len(rows)}', flush=True)
    o = ROOT / 'results' / 'scores' / f"{a.model.split('/')[-1]}{'_test' if a.limit else ''}{'' if a.sample == 'eval_sample' else '__' + a.sample}.npz"
    o.parent.mkdir(parents=True, exist_ok=True)
    np.savez(o, logp=np.concatenate(out), ntok=ntok, keys=np.array(KEYS), files=df.file.values)
    print('saved', o)

if __name__ == '__main__':
    main()
