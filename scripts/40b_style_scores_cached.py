"""Same output as 40_style_scores.py, but the image+prompt prefix is encoded ONCE per image and its KV cache is
shared by the 27 option continuations (needed for InternVL, whose tiled images give thousands of tokens).
Valid for models with standard 1-D RoPE (InternVL3); Qwen-VL (M-RoPE) uses 40_style_scores.py.
"""
import os
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.modules['torchaudio'] = None
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache

sys.path.insert(0, str(Path(__file__).parent))
from common import PROMPTS, STYLE_NAMES

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
KEYS = list(STYLE_NAMES)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--sample', default='eval_sample')
    ap.add_argument('--root', default=str(WA))
    a = ap.parse_args()
    df = pd.read_csv(ROOT / 'data' / f'{a.sample}.csv')
    if a.limit:
        df = df.head(a.limit)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS['style']}]}]
    prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
    ans = [proc.tokenizer(STYLE_NAMES[k], add_special_tokens=False)['input_ids'] for k in KEYS]
    ntok = np.array([len(t) for t in ans]); K = len(KEYS); M = int(ntok.max())
    A = torch.full((K, M), proc.tokenizer.pad_token_id or 0, dtype=torch.long)
    Am = torch.zeros((K, M), dtype=torch.long)
    for k, t in enumerate(ans):
        A[k, :len(t)] = torch.tensor(t); Am[k, :len(t)] = 1
    A, Am = A.cuda(), Am.cuda()
    out = []
    for i, r in enumerate(df.to_dict('records')):
        im = Image.open(Path(a.root) / r['path']).convert('RGB')
        inp = proc(text=[prompt], images=[im], return_tensors='pt').to('cuda')
        P = inp['input_ids'].shape[1]
        with torch.inference_mode():
            o = model(**inp, use_cache=True, logits_to_keep=1)
            first = o.logits[0, -1].float().log_softmax(-1)  # predicts answer token 1
            cache = o.past_key_values
            cache.batch_repeat_interleave(K)
            att = torch.cat([torch.ones((K, P), dtype=torch.long, device='cuda'), Am], 1)
            pos = (P + torch.arange(M, device='cuda'))[None].expand(K, M)
            o2 = model(input_ids=A, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
            lp = o2.logits.float().log_softmax(-1)  # position j predicts answer token j+1
        res = first[A[:, 0]].clone()
        for k in range(K):
            n = int(ntok[k])
            if n > 1:
                res[k] += lp[k, :n - 1].gather(-1, A[k, 1:n, None]).sum()
        out.append(res.cpu().numpy())
        if i % 250 == 0:
            print(f'{i + 1}/{len(df)}', flush=True)
    o = ROOT / 'results' / 'scores' / f"{a.model.split('/')[-1]}{'_test' if a.limit else ''}{'' if a.sample == 'eval_sample' else '__' + a.sample}.npz"
    o.parent.mkdir(parents=True, exist_ok=True)
    np.savez(o, logp=np.stack(out), ntok=ntok, keys=np.array(KEYS), files=df.file.values)
    print('saved', o)

if __name__ == '__main__':
    main()
