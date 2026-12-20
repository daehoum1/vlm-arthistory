"""Revision-1 extra zero-shot runs (does not modify 10_infer.py).
Variants:
  styleYearCond : style prompt prefixed with the model's OWN generated year (from results/raw/<tag>__year__full.jsonl)
  joint         : one prompt asking for style and year together
  title         : free-text title/artist recognition
  crop80/year   : year prompt on the central 80% (width and height) crop of the image
  blank/year    : year prompt with a uniform grey image (visual-information ablation)
  hires/year    : Qwen only, max_pixels 896*896 instead of 448*448
Output: results/raw/<tag>__<variant>__<sample>.jsonl (resumable)
"""
import os
import argparse, json, re, sys
from pathlib import Path
import pandas as pd
sys.modules['torchaudio'] = None
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
sys.path.insert(0, str(Path(__file__).parent))
from common import PROMPTS, STYLE_LIST_TEXT, parse_style, parse_year

ROOT = Path(__file__).resolve().parents[1]
JOINT = ('What art style or movement does this painting belong to, and in what year was it most likely created? '
         f'Choose the style from the following list: {STYLE_LIST_TEXT}. '
         'Answer exactly in the form: Style: <style name>; Year: <four-digit year>.')
TITLE = ('What is the title of this painting and who painted it? Answer exactly in the form: '
         'Title: <title>; Artist: <artist name>. If you do not know, give your best guess.')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--variant', required=True)
    ap.add_argument('--sample', default='eval_sample'); ap.add_argument('--root', default=os.environ.get('WIKIART_ROOT', 'images/wikiart'))
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    tag = a.model.split('/')[-1]
    df = pd.read_csv(ROOT / 'data' / f'{a.sample}.csv')
    out = ROOT / 'results' / 'raw' / f'{tag}__{a.variant}__{a.sample}.jsonl'
    done = {json.loads(l)['file'] for l in out.open()} if out.exists() else set()
    df = df[~df.file.isin(done)]
    mp = 896 * 896 if a.variant == 'hires' else 448 * 448
    pkw = dict(max_pixels=mp, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw); proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    own = None
    if a.variant == 'styleYearCond':
        own = pd.read_json(ROOT / 'results' / 'raw' / f'{tag}__year__full.jsonl', lines=True).set_index('file').pred
    def text(r):
        if a.variant == 'styleYearCond':
            y = own.get(r['file'])
            pre = f'This painting was most likely created around {int(y)}. ' if pd.notna(y) else ''
            return pre + PROMPTS['style']
        return {'joint': JOINT, 'title': TITLE}.get(a.variant, PROMPTS['year'])
    def image(r):
        if a.variant == 'blank':
            return Image.new('RGB', (448, 448), (128, 128, 128))
        im = Image.open(Path(a.root) / r['path']).convert('RGB')
        if a.variant == 'crop80':
            w, h = im.size; dx, dy = int(w * 0.1), int(h * 0.1)
            im = im.crop((dx, dy, w - dx, h - dy))
        return im
    maxnew = 48 if a.variant in ('title', 'joint') else 24
    rows = df.to_dict('records')
    with out.open('a') as f:
        for i in range(0, len(rows), a.batch):
            b = rows[i:i + a.batch]
            prompts = [proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text(r)}]}],
                                                add_generation_prompt=True) for r in b]
            inp = proc(text=prompts, images=[image(r) for r in b], return_tensors='pt', padding=True).to('cuda')
            with torch.inference_mode():
                g = model.generate(**inp, max_new_tokens=maxnew, do_sample=False)
            for r, t in zip(b, proc.batch_decode(g[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)):
                rec = {'file': r['file'], 'answer': t.strip()}
                if a.variant == 'styleYearCond':
                    rec['pred'], rec['parse'] = parse_style(t)
                elif a.variant == 'joint':
                    m = re.search(r'style\s*:\s*(.*?)(;|year|$)', t, re.I | re.S)
                    rec['pred_style'], rec['parse_style'] = parse_style(m.group(1) if m else t)
                    m2 = re.search(r'year\s*:\s*(.*)', t, re.I | re.S)
                    rec['pred_year'], rec['parse_year'] = parse_year(m2.group(1) if m2 else t)
                elif a.variant != 'title':
                    rec['pred'], rec['parse'] = parse_year(t)
                f.write(json.dumps(rec) + '\n')
            f.flush()
            if i % 800 == 0: print(f'{i + len(b)}/{len(rows)}', flush=True)

if __name__ == '__main__':
    main()
