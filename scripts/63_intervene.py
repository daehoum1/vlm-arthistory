"""Revision-1 interventions with HELD-OUT (fold-wise, artist-disjoint) directions.

Each evaluation image i uses the direction estimated without its artist's fold (results/directions/<tag>.npz).
Intervention at the output of decoder layer(s) L:
  add     h' = h + alpha * nbar_L * u
  remove  h' = h - beta * ((h - mu_L)^T u) u
Positions: all (prefill + every decoding step; the original RQ5 setting), lastgen (last prompt token + decoding steps),
prompt (prefill only, all prompt tokens),
last (prefill, last prompt token only), image (prefill, image-token positions only), gen (decoding steps only).
Specs are given as a JSON list via --specs; each spec: {name, mode, dir, layers:[..], strength, pos, task}.
Per-image outputs appended to results/intervene/<tag>__<run>.jsonl (resumable by (spec name, file)).
"""
import os
import argparse, json, sys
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

class Hook:
    def __init__(self):
        self.spec = None
    def __call__(self, mod, inp, out):
        s = self.spec
        if s is None or not getattr(mod, '_active', False):
            return out
        h = out[0] if isinstance(out, tuple) else out
        T = h.shape[1]
        prefill = T > 1
        if s['pos'] == 'gen' and prefill: return out
        if s['pos'] in ('prompt', 'last', 'image') and not prefill: return out
        # 'lastgen': last prompt token in the prefill pass and every decoding step (where u and mu were estimated)
        u, mu, nb = s['u'][mod.layer_idx], s['mu'][mod.layer_idx], s['nbar'][mod.layer_idx]  # [B,d], [B,d], [B]
        if s['mode'] == 'add':
            delta = (s['strength'] * nb)[:, None, None] * u[:, None, :]
            delta = delta.expand(-1, T, -1)
        else:
            proj = ((h.float() - mu[:, None, :]) * u[:, None, :]).sum(-1, keepdim=True)
            delta = -s['strength'] * proj * u[:, None, :]
        if s['pos'] == 'last' or (s['pos'] == 'lastgen' and prefill):
            m = torch.zeros(h.shape[:2], device=h.device, dtype=torch.bool); m[:, -1] = True
        elif s['pos'] == 'image':
            m = s['imgmask']
        else:
            m = torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
        h2 = h + (delta * m[..., None]).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--specs', required=True, help='JSON file with a list of specs')
    ap.add_argument('--images', required=True, help='csv with file,path (subset of eval_sample or wd_sample)')
    ap.add_argument('--root', default=os.environ.get('WIKIART_ROOT', 'images/wikiart'))
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--cross-source', action='store_true', help='images not in eval sample: use the fold-0..4 mean direction')
    a = ap.parse_args()
    tag = a.model.split('/')[-1]
    D = np.load(ROOT / 'results' / 'directions' / f'{tag}.npz', allow_pickle=True)
    fold_of = dict(zip(D['files'], D['fold']))
    imgs = pd.read_csv(a.images)
    specs = json.load(open(a.specs))
    pkw = dict(max_pixels=448 * 448, min_pixels=128 * 28 * 28) if 'Qwen' in a.model else {}
    proc = AutoProcessor.from_pretrained(a.model, **pkw); proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    img_tok = getattr(model.config, 'image_token_id', None) or getattr(model.config, 'image_token_index', None)
    layers = model.model.language_model.layers
    hook = Hook()
    for i, l in enumerate(layers):
        l.layer_idx = i; l.register_forward_hook(hook)
    out = ROOT / 'results' / 'intervene' / f'{tag}__{a.run}.jsonl'; out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {(json.loads(x)['spec'], json.loads(x)['file']) for x in out.open()}
    def vec(name, f, L):
        if a.cross_source:  # average of the five fold directions, renormalised
            v = np.mean([D[f'{name}|{k}|{L}'] for k in range(5)], 0); return v / np.linalg.norm(v)
        return D[f'{name}|{f}|{L}']
    def stat(key, f, L):
        if a.cross_source:
            return np.mean([D[f'{key}|{k}|{L}'] for k in range(5)], 0)
        return D[f'{key}|{f}|{L}']
    with out.open('a') as fo:
        for s in specs:
            todo = imgs[[(s['name'], f) not in done for f in imgs.file]]
            if not len(todo): continue
            msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPTS[s['task']]}]}]
            prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
            parse = parse_year if s['task'] == 'year' else parse_style
            rows = todo.to_dict('records')
            for i in range(0, len(rows), a.batch):
                b = rows[i:i + a.batch]
                fl = [0 if a.cross_source else int(fold_of[r['file']]) for r in b]
                ims = [Image.open(Path(a.root) / r['path']).convert('RGB') for r in b]
                inp = proc(text=[prompt] * len(b), images=ims, return_tensors='pt', padding=True).to('cuda')
                if s['mode'] != 'none':
                    T = lambda fn: {L: torch.tensor(np.stack([fn(f, L) for f in fl]), device='cuda', dtype=torch.float32) for L in s['layers']}
                    hook.spec = dict(mode=s['mode'], pos=s['pos'], strength=float(s['strength']),
                                     u=T(lambda f, L: vec(s['dir'], f, L)), mu=T(lambda f, L: stat('mu', f, L)),
                                     nbar={L: torch.tensor([float(stat('nbar', f, L)) for f in fl], device='cuda') for L in s['layers']},
                                     imgmask=(inp['input_ids'] == img_tok))
                    hook.layers = set(s['layers'])
                    # only hook the requested layers
                    for L in range(len(layers)):
                        layers[L]._active = L in hook.layers
                with torch.inference_mode():
                    g = model.generate(**inp, max_new_tokens=24, do_sample=False)
                hook.spec = None
                txt = proc.batch_decode(g[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
                for r, t in zip(b, txt):
                    p, st = parse(t)
                    fo.write(json.dumps(dict(spec=s['name'], file=r['file'], answer=t.strip(), pred=p, parse=st)) + '\n')
                fo.flush()
            print('done', s['name'], flush=True)

if __name__ == '__main__':
    main()
