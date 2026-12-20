"""Zero-shot generation with an HF vision-language model (transformers backend).

Example:
  python scripts/10_infer.py --model Qwen/Qwen2.5-VL-7B-Instruct --task year --per-style 20
Writes results/raw/<model_tag>__<task>__<sample_tag>.jsonl (resumable).
"""
import os
import argparse, json, sys
from pathlib import Path

import pandas as pd
sys.modules['torchaudio'] = None  # broken torchaudio in this env; not needed
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from common import PROMPTS, STYLE_NAMES, parse_style, parse_year
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))

_names = sorted(STYLE_NAMES.values())
_shuf = list(np.random.default_rng(7).permutation(_names))
VARIANTS = {
    'yearB': 'Estimate when this artwork was made. Reply with one four-digit year and nothing else.',
    'styleRev': PROMPTS['style'].replace(', '.join(_names), ', '.join(_names[::-1])),
    'styleShuf': PROMPTS['style'].replace(', '.join(_names), ', '.join(_shuf)),
    'styleB': ('Identify the artistic movement of this painting. Pick one label from: ' + ', '.join(_shuf)
               + '. Reply with the label only.'),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--task', choices=list(PROMPTS), required=True)
    ap.add_argument('--per-style', type=int, default=0, help='0 = full eval sample')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-pixels', type=int, default=448 * 448)
    ap.add_argument('--sample', default='eval_sample', help='data/<sample>.csv (file, path)')
    ap.add_argument('--root', default=str(WA), help='image root for the path column')
    ap.add_argument('--variant', default='', help='robustness prompt variant: yearB, styleRev, styleShuf, styleB')
    a = ap.parse_args()

    df = pd.read_csv(ROOT / 'data' / f'{a.sample}.csv')
    tag = 'full' if a.sample == 'eval_sample' else a.sample
    if a.per_style:
        df = df.groupby('style', group_keys=False).apply(lambda g: g.sample(min(len(g), a.per_style), random_state=0))
        tag = f'pilot{a.per_style}'
    mtag = a.model.split('/')[-1]
    if a.variant:
        tag += f'_{a.variant}'
    out = ROOT / 'results' / 'raw' / f'{mtag}__{a.task}__{tag}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)['file'] for l in out.open()}
    df = df[~df.file.isin(done)]
    print(f'{len(done)} done, {len(df)} to go -> {out}', flush=True)

    pkw = dict(max_pixels=a.max_pixels, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw)
    proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    parse = parse_style if a.task == 'style' else parse_year
    text = VARIANTS[a.variant] if a.variant else PROMPTS[a.task]
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
    # Qwen3.5 checkpoints are hybrid reasoning models: disable the thinking block so that the answer is produced directly
    ctk = dict(enable_thinking=False) if 'Qwen3.5' in a.model else {}
    prompt = proc.apply_chat_template(msg, add_generation_prompt=True, **ctk)

    rows = df.to_dict('records')
    with out.open('a') as f:
        for i in range(0, len(rows), a.batch):
            b = rows[i:i + a.batch]
            imgs = [Image.open(Path(a.root) / r['path']).convert('RGB') for r in b]
            inp = proc(text=[prompt] * len(b), images=imgs, return_tensors='pt', padding=True).to('cuda')
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=24, do_sample=False)
            texts = proc.batch_decode(gen[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
            for r, t in zip(b, texts):
                pred, status = parse(t)
                f.write(json.dumps({'file': r['file'], 'answer': t.strip(), 'pred': pred, 'parse': status}) + '\n')
            f.flush()
            print(f'{i + len(b)}/{len(rows)}', flush=True)

if __name__ == '__main__':
    main()
