"""RQ5: causal test of the internal time direction (activation steering).

Direction u_L = normalised covariance between the last-prompt-token hidden state at layer L and the true year
(fit on the 5,580 eval images, results/hidden/<tag>.npz). During generation we add  a * |h_L| * u_L  to the
residual stream output of decoder layer L at every position; a is a fraction of the mean hidden-state norm at L.
Control: random unit directions with the same absolute norm. Probe set: 280 images, 40 per century.
Outputs results/steer__<tag>.csv: task, layer, direction, seed, alpha, file, pred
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
from common import PROMPTS, parse_style, parse_year

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
ALPHAS = [-8, -4, -2, 0, 2, 4, 8]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--layers', default='8,16,24')
    ap.add_argument('--tasks', default='year,style')
    ap.add_argument('--n-random', type=int, default=2)
    ap.add_argument('--per-century', type=int, default=40)
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--alphas', default='-0.5,-0.3,-0.15,0,0.15,0.3,0.5')
    a = ap.parse_args()
    tag = a.model.split('/')[-1]
    ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
    ev['cent'] = ev.year // 100
    sub = ev.groupby('cent', group_keys=False).apply(lambda d: d.sample(min(len(d), a.per_century), random_state=1)).reset_index(drop=True)
    z = np.load(ROOT / 'results' / 'hidden' / f'{tag}.npz', allow_pickle=True)
    yr = ev.set_index('file').loc[z['files'], 'year'].values.astype(np.float32)
    pkw = dict(max_pixels=448 * 448, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw); proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    layers = model.model.language_model.layers
    state = {'vec': None}
    def hook(mod, inp, out):
        if state['vec'] is None: return out
        if isinstance(out, tuple):
            return (out[0] + state['vec'],) + tuple(out[1:])
        return out + state['vec']
    imgs = [Image.open(WA / p).convert('RGB') for p in sub.path]
    rows = []
    rng = np.random.default_rng(0)
    for L in [int(x) for x in a.layers.split(',')]:
        H = z['last'][:, L + 1].astype(np.float32)  # index 0 = embeddings, so decoder layer L output = L+1
        Hc = H - H.mean(0); u = (Hc * (yr - yr.mean())[:, None]).mean(0); u /= np.linalg.norm(u)
        sig = (Hc @ u).std(); hn = np.linalg.norm(H, axis=1).mean()
        r_proj = np.corrcoef(Hc @ u, yr)[0, 1]
        dirs = [('time', 0, u)] + [('random', s, (lambda v: v / np.linalg.norm(v))(rng.standard_normal(len(u)).astype(np.float32)))
                                    for s in range(a.n_random)]
        h = layers[L].register_forward_hook(hook)
        print(f'layer {L}: sigma {sig:.2f}, corr(proj, year) {r_proj:.3f}, |h| {np.linalg.norm(H, axis=1).mean():.1f}', flush=True)
        for task in a.tasks.split(','):
            msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS[task]}]}]
            prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
            parse = parse_year if task == 'year' else parse_style
            for dname, seed, d in dirs:
                for al in [float(x) for x in a.alphas.split(',')]:
                    if al == 0 and dname == 'random': continue
                    state['vec'] = torch.tensor(al * hn * d, dtype=torch.bfloat16, device='cuda') if al else None
                    preds = []
                    for i in range(0, len(sub), a.batch):
                        inp = proc(text=[prompt] * len(imgs[i:i + a.batch]), images=imgs[i:i + a.batch], return_tensors='pt', padding=True).to('cuda')
                        with torch.inference_mode():
                            g = model.generate(**inp, max_new_tokens=24, do_sample=False)
                        preds += [parse(t)[0]
                                  for t in proc.batch_decode(g[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)]
                    for f, p in zip(sub.file, preds):
                        rows.append(dict(task=task, layer=L, direction=dname, seed=seed, alpha=al, file=f, pred=p))
                    state['vec'] = None
                    print(task, L, dname, seed, al, flush=True)
        h.remove()
        pd.DataFrame(rows).to_csv(ROOT / 'results' / f'steer__{tag}.csv', index=False)
    print('saved')

if __name__ == '__main__':
    main()
