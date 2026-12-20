"""Revision 1 (R2-3.4): style classifiers from frozen CLIP/SigLIP features as temporal-error references.
zero-shot : cosine to text embeddings of 'a painting in the style of {name}.' (+ 'an artwork, {name} style.') averaged
supervised: multinomial logistic regression (C=1, standardised features), GroupKFold(5) by artist over ALL 47,947 dated
            WikiArt images; eval-sample images predicted out-of-fold (their artist unseen in training).
Output: results/rev1/clip_style_preds.csv (file, <method> columns) and errors via 90_rev_errors.error_rows
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch, open_clip
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).parent))
from common import STYLE_NAMES
from importlib import import_module
E = import_module('90_rev_errors')
ROOT = Path(__file__).resolve().parents[1]
MODELS = {'siglip_so400m': ('ViT-SO400M-14-SigLIP-384', 'webli'), 'clip_l14': ('ViT-L-14', 'openai')}
KEYS = list(STYLE_NAMES)

def main():
    meta = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet')
    ev = E.ev
    preds = pd.DataFrame(index=ev.index)
    for name, (mn, pt) in MODELS.items():
        z = np.load(ROOT / 'results' / 'enc' / f'{name}.npz', allow_pickle=True)
        X = z['X'].astype(np.float32); df = meta.set_index('file').loc[z['files']]
        pos = pd.Series(np.arange(len(df)), index=z['files'])
        model, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); tok = open_clip.get_tokenizer(mn)
        with torch.inference_mode():
            T = []
            for k in KEYS:
                t = tok([f'a painting in the style of {STYLE_NAMES[k]}.', f'an artwork, {STYLE_NAMES[k]} style.']).cuda()
                e = torch.nn.functional.normalize(model.encode_text(t).float(), dim=-1).mean(0)
                T.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
        T = np.stack(T)
        Xe = X[pos.loc[ev.index].values]
        preds[f'{name}_zeroshot'] = np.array(KEYS)[(Xe @ T.T).argmax(1)]
        y = df['style'].values; g = df.artist_slug.values
        oof = np.empty(len(df), dtype=object)
        evpos = pos.loc[ev.index].values
        for f, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
            te = np.intersect1d(te, evpos)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=300, n_jobs=20).fit((X[tr] - mu) / sd, y[tr])
            oof[te] = clf.predict((X[te] - mu) / sd); print(name, 'fold', f, flush=True)
        preds[f'{name}_supervised'] = oof[evpos]
        del model; torch.cuda.empty_cache()
    preds.to_csv(ROOT / 'results' / 'rev1' / 'clip_style_preds.csv')
    rng = np.random.default_rng(0); rows = []
    for c in preds.columns:
        p = preds[c]
        r = E.error_rows(c, p, ev['style'].values, ev.year.values, ev.artist_slug.values, rng)
        r['acc'] = (p.values == ev['style'].values).mean(); r['family_acc'] = (E.fam(p.values) == E.fam(ev['style'].values)).mean()
        rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'rev1' / 'errors_clip.csv', index=False)
    print(out.round(3).to_string())

if __name__ == '__main__':
    main()
