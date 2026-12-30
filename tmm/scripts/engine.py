"""Prefix-cached generation with interventions at the last prompt token and the generated tokens.

All interventions used here act only on the last prompt token and on generated tokens. Because attention is causal, the
key-value cache of the preceding prompt tokens is identical for every condition, so one prefill per (image, prompt)
serves all conditions: the last token is fed separately and the cache is cropped back after each condition. The image
prefix is likewise shared by all questions about the same image.
Hooks therefore act on every single-token forward pass and never on the prefill.

Operation on the output h of decoder layer L (float32 arithmetic, written back in the model dtype):
  add     h' = h + v                         v: [B, d]
  remove  h' = h - beta * U^T U (h - mu)     U: [B or 1, k, d] orthonormal rows, mu: [B or 1, d]
  match   h' = h - beta * ((h - mu).u) v     control with the per-painting displacement of the time removal, along v
Knockout: the single token cannot attend to a set of prefix positions in a set of layers.
"""
import copy, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.modules['torchaudio'] = None  # broken torchaudio in this environment
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
Image.MAX_IMAGE_PIXELS = None
_sdpa = ALL_ATTENTION_FUNCTIONS['sdpa']
def _sdpa_single(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """Single-token queries with shared key-value heads: the heads of a group are passed as query positions, which is the same
    computation without copying the cache once per head. Everything else goes to the library function."""
    g = getattr(module, 'num_key_value_groups', 1)
    if query.shape[2] != 1 or g == 1: return _sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
    N, H, _, d = query.shape; o = torch.nn.functional.scaled_dot_product_attention(query.view(N, H // g, g, d), key, value, attn_mask=attention_mask, scale=scaling)
    return o.reshape(N, H, 1, d).transpose(1, 2).contiguous(), None
ALL_ATTENTION_FUNCTIONS['sdpa'] = _sdpa_single

class Engine:
    def __init__(self, hub_id, max_new_tokens=24):
        self.hub_id = hub_id; self.qwen = 'Qwen' in hub_id; self.max_new = max_new_tokens
        pkw = dict(max_pixels=448 * 448, min_pixels=128 * 28 * 28) if self.qwen else {}
        self.proc = AutoProcessor.from_pretrained(hub_id, **pkw); self.proc.tokenizer.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(hub_id, dtype=torch.bfloat16).cuda().eval()
        c = self.model.config
        self.img_tok = getattr(c, 'image_token_id', None) or getattr(c, 'image_token_index', None)
        self.layers = self.model.model.language_model.layers
        e = self.model.generation_config.eos_token_id; self.eos = set(e if isinstance(e, (list, tuple)) else [e])
        self.pad = self.proc.tokenizer.pad_token_id
        self.ops, self.ko, self.rec, self.states, self.multi = None, None, None, None, None; self.mcap = None
        self.hooks = [l.register_forward_hook(self._post(i)) for i, l in enumerate(self.layers)]
        self.hooks += [l.register_forward_pre_hook(self._pre(i), with_kwargs=True) for i, l in enumerate(self.layers)]
        self.pool = ThreadPoolExecutor(8); self._tl = threading.local(); self._lk = threading.Lock()     # fast tokenizers are not thread safe

    # ---- hooks -------------------------------------------------------------------------------------------------
    def _post(self, L):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] != 1: return out
            if self.multi is not None: return self._multi_hook(L, h, out)
            if self.ops and L in self.ops:
                x = h[:, 0].float(); y = x
                for op in self.ops[L]:
                    if op['mode'] == 'add': y = y + op['v']
                    elif op['mode'] == 'match':     # same signed amount as removing u, but taken along v (orthogonal to u)
                        y = y - op['beta'] * ((y - op['mu']) * op['u']).sum(-1, keepdim=True) * op['v']
                    else:
                        U, mu = op['U'], op['mu']
                        z = torch.einsum('bkd,bd->bk', U.expand(len(y), -1, -1), y - mu)
                        y = y - op['beta'] * torch.einsum('bk,bkd->bd', z, U.expand(len(y), -1, -1))
                y2 = y.to(h.dtype)
                if self.rec is not None and L in self.diag_u:
                    d = self.diag_u[L]; r = lambda t: ((t - d['mu']) * d['u']).sum(-1)
                    self.rec.setdefault(L, []).append(torch.stack([r(x), r(y2.float()), (y2.float() - x).norm(dim=-1), x.norm(dim=-1)], -1))
                h = y2[:, None]
                if self.states is not None: self.states[L] = h[:, 0].float()
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            if self.rec is not None and L in self.diag_u:
                x = h[:, 0].float(); d = self.diag_u[L]; z = ((x - d['mu']) * d['u']).sum(-1)
                self.rec.setdefault(L, []).append(torch.stack([z, z, torch.zeros_like(z), x.norm(dim=-1)], -1))
            if self.states is not None: self.states[L] = h[:, 0].float()
            return out
        return f

    def _multi_hook(self, L, h, out):
        M = self.multi; C = M['C']; x = h[:, 0].float(); y = x.view(C, -1, x.shape[-1]); m = M['layers'].get(L)
        if m is not None:
            y0 = y
            if m['inc'] is not None:                         # displacement along v whose running total equals the current z = (h - mu).u
                if L == M['first']: M['prev'] = torch.zeros(C, y.shape[1], 1, device=y.device)
                z = ((y0 - m['mu']) * m['iu']).sum(-1, keepdim=True); y = y - m['inc'] * (z - M['prev']) * m['iv']; M['prev'] = torch.where(m['inc'] > 0, z, M['prev'])
            if m['R'] is not None: y = y - torch.einsum('cbk,cbkd->cbd', torch.einsum('cbkd,cbd->cbk', m['R'].expand(-1, y.shape[1], -1, -1), y - m['mu']) * m['beta'], m['W'].expand(-1, y.shape[1], -1, -1))
            y = y + m['add']
        y2 = y.reshape(x.shape).to(h.dtype)
        if self.rec is not None and L in self.diag_u:
            d = self.diag_u[L]; B = y.shape[1]; r = lambda t: ((t.view(C, B, -1) - d['mu']) * d['u']).sum(-1).view(-1); y3 = y2.float()
            self.rec.setdefault(L, []).append(torch.stack([r(x), r(y3), (y3 - x).norm(dim=-1), x.norm(dim=-1)], -1))
        if self.mcap is not None and L in self.mcap: self.mcap[L].append(y2.float())       # states of every single-token step
        if m is None: return out
        h = y2[:, None]; return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def _pre(self, L):
        def f(mod, args, kw):
            if self.multi is not None and self.multi['ko'] is not None:
                h = args[0] if args else kw['hidden_states']
                if h.shape[1] != 1: return None
                S, m = self.klen, kw.get('attention_mask'); b = torch.zeros(len(h), 1, 1, S, dtype=torch.bool, device=h.device); B = len(h) // self.multi['C']; hit = False
                for c, k in enumerate(self.multi['ko']):
                    if k is not None and L in k['layers']: b[c * B:(c + 1) * B, 0, 0, :k['mask'].shape[1]] = k['mask']; hit = True
                if not hit: return None
                kw['attention_mask'] = ~b if m is None else (m[..., :S] & ~b if m.dtype == torch.bool else m[..., :S].masked_fill(b, torch.finfo(m.dtype).min)); return args, kw
            if self.ko is None or L not in self.ko['layers']: return None
            h = args[0] if args else kw['hidden_states']
            if h.shape[1] != 1: return None
            blocked = self.ko['mask']                               # [B, prefix], True = blocked
            S = self.klen; m = kw.get('attention_mask')
            b = torch.zeros(len(h), 1, 1, S, dtype=torch.bool, device=h.device); b[:, 0, 0, :blocked.shape[1]] = blocked
            if m is None: m2 = ~b
            elif m.dtype == torch.bool: m2 = m[..., :S] & ~b
            else: m2 = m[..., :S].masked_fill(b, torch.finfo(m.dtype).min)
            kw['attention_mask'] = m2
            return args, kw
        return f

    # ---- inputs ------------------------------------------------------------------------------------------------
    def prompt(self, text, proc=None):
        msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        kw = dict(enable_thinking=False) if 'Qwen3.5' in self.hub_id else {}
        return (proc or self.proc).apply_chat_template(msg, add_generation_prompt=True, **kw)

    def suffix(self, text, proc=None):
        """Token ids after the last image token (starts at a special token, so tokenization is unaffected by the split)."""
        p = proc or self.proc; s = self.prompt(text, p); ph = p.image_token; r = s[s.rindex(ph) + len(ph):]
        return p.tokenizer.encode(r if self.qwen else p.end_image_token + r, add_special_tokens=False)

    def prepare(self, paths, text='x'):
        ims = list(self.pool.map(lambda p: Image.open(p).convert('RGB'), paths))
        if not hasattr(self._tl, 'proc'):
            with self._lk: self._tl.proc = copy.deepcopy(self.proc)
        p = self._tl.proc; return p(text=[self.prompt(text, p)] * len(paths), images=ims, return_tensors='pt', padding=True), len(self.suffix(text, p))

    @torch.inference_mode()
    def prefill_image(self, inp, n_suffix):
        """Forward pass over everything up to the last image token, shared by all questions about the image."""
        inp = inp.to('cuda'); ids, att = inp['input_ids'], inp['attention_mask']; P = ids.shape[1] - n_suffix
        assert (ids[:, P - 1] == self.img_tok).all() and not (ids[:, P:] == self.img_tok).any()
        if self.qwen:
            pos, _ = self.model.model.get_rope_index(ids, image_grid_thw=inp['image_grid_thw'], attention_mask=att, mm_token_type_ids=inp['mm_token_type_ids'])
        else:
            pos = (att.long().cumsum(-1) - 1).masked_fill(att == 0, 0)
        kw = {k: v for k, v in inp.items() if k in ('pixel_values', 'image_grid_thw')}
        if 'mm_token_type_ids' in inp: kw['mm_token_type_ids'] = inp['mm_token_type_ids'][:, :P]
        o = self.model(input_ids=ids[:, :P], attention_mask=att[:, :P], position_ids=pos[..., :P], use_cache=True, logits_to_keep=1, **kw)
        return dict(cache=o.past_key_values, att=att[:, :P], pos0=pos[..., P:P + 1], P0=P, img=ids[:, :P] == self.img_tok)

    @torch.inference_mode()
    def ask(self, base, texts):
        """Feed the question (all tokens but the last); the cache is first cropped back to the image prefix."""
        base['cache'].crop(base['P0']); S = [self.suffix(t) for t in texts]; n = len(S[0]); assert all(len(x) == n for x in S)
        S = torch.tensor(S, device='cuda'); B, P0 = len(S), base['P0']; att = torch.cat([base['att'], base['att'].new_ones(B, n)], 1)
        pos = base['pos0'] + torch.arange(n, device='cuda'); self.model(input_ids=S[:, :-1], attention_mask=att[:, :-1], position_ids=pos[..., :-1], past_key_values=base['cache'], use_cache=True, logits_to_keep=1)
        pad = torch.zeros(B, n - 1, dtype=torch.bool, device='cuda'); img = torch.cat([base['img'], pad], 1); post = torch.cat([torch.zeros_like(base['img']), ~pad], 1)
        return dict(cache=base['cache'], last=S[:, -1:], att=att, pos=pos[..., -1:], P=P0 + n - 1, img=img, post=post)

    @torch.inference_mode()
    def run(self, st, ops=None, ko=None, decode=True, record=False, states=False, first_logits=None):
        """Greedy continuation under one condition. Returns texts, diagnostics, states and optional first-step logits."""
        self.ops, self.ko = ops, ko; self.rec = {} if record else None; self.states = {} if states else None
        cache, P = st['cache'], st['P']; B = len(st['last'])
        tok, att, pos = st['last'], st['att'], st['pos']; out, done, fl = [], torch.zeros(B, dtype=torch.bool, device='cuda'), None
        try:
            for step in range(self.max_new if decode else 1):
                self.klen = P + step + 1
                o = self.model(input_ids=tok, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
                lg = o.logits[:, -1]
                if step == 0 and first_logits is not None: fl = lg.float().log_softmax(-1)[:, first_logits].cpu().numpy()
                if not decode: break
                nx = lg.argmax(-1); nx = torch.where(done, torch.full_like(nx, self.pad), nx); out.append(nx)
                done = done | torch.isin(nx, torch.tensor(sorted(self.eos), device='cuda'))
                if done.all(): break
                if self.states is not None: self.states = None      # keep the last-prompt-token states only
                tok = nx[:, None]; att = torch.cat([att, att.new_ones(B, 1)], 1); pos = pos + 1
        finally:
            self.model.model.rope_deltas = None if self.qwen else getattr(self.model.model, 'rope_deltas', None)
            sts, rec = self.states, self.rec; self.ops = self.ko = self.rec = self.states = None; cache.crop(P)
        txt = self.proc.batch_decode(torch.stack(out, 1), skip_special_tokens=True) if out else None
        dg = {L: torch.stack(v, 1).cpu().numpy() for L, v in rec.items()} if rec is not None else None  # [B, steps, 4]
        return dict(text=txt, diag=dg, states=sts, first=fl)

    # ---- several conditions in one batch -----------------------------------------------------------------------
    @staticmethod
    def merge(opsl):
        """Conditions (dict layer -> list with one op) -> per-layer tensors with leading condition axis."""
        out = {}
        for L in sorted(set().union(*[set(o or {}) for o in opsl])):
            its = [(o or {}).get(L, [None])[0] for o in opsl]; g = next(i for i in its if i is not None); d = (g['v'] if g['mode'] != 'remove' else g['U']).shape[-1]; dev = 'cuda'
            rw = []
            for i in its:
                if i is None or i['mode'] in ('add', 'inc'): rw.append(None)
                elif i['mode'] == 'remove': rw.append((i['U'], i['U'], i['mu'], i['beta']))
                else: rw.append((i['u'][:, None], i['v'][:, None], i['mu'], i['beta']))
            n = max([r[0].shape[0] for r in rw if r] + [i['v'].shape[0] for i in its if i is not None and i['mode'] in ('add', 'inc')] + [1]); k = max([r[0].shape[1] for r in rw if r] + [0]); C = len(its)
            R = W = None; mu = torch.zeros(C, n, d, device=dev); be = torch.zeros(C, 1, 1, device=dev); ad = torch.zeros(C, n, d, device=dev)
            if k:
                R, W = torch.zeros(C, n, k, d, device=dev), torch.zeros(C, n, k, d, device=dev)
                for c, r in enumerate(rw):
                    if r: q = r[0].shape[1]; R[c, :, :q] = r[0]; W[c, :, :q] = r[1]; mu[c] = r[2]; be[c] = r[3]
            for c, i in enumerate(its):
                if i is not None and i['mode'] == 'add': ad[c] = i['v']
            inc = iu = iv = None
            if any(i is not None and i['mode'] == 'inc' for i in its):
                inc = torch.zeros(C, 1, 1, device=dev); iu = torch.zeros(C, n, d, device=dev); iv = torch.zeros(C, n, d, device=dev)
                for c, i in enumerate(its):
                    if i is not None and i['mode'] == 'inc': inc[c] = 1.0; iu[c] = i['u']; iv[c] = i['v']; mu[c] = i['mu']
            out[L] = dict(R=R, W=W, mu=mu, beta=be, add=ad, inc=inc, iu=iu, iv=iv)
        return out

    @torch.inference_mode()
    def tile(self, st, C):
        c = DynamicCache()
        for i, l in enumerate(st['cache'].layers): c.update(l.keys[..., :st['P'], :].repeat(C, 1, 1, 1), l.values[..., :st['P'], :].repeat(C, 1, 1, 1), i)
        return dict(st, cache=c, last=st['last'].repeat(C, 1), att=st['att'].repeat(C, 1), pos=st['pos'].repeat(*([1] * (st['pos'].ndim - 2)), C, 1), C=C)

    @torch.inference_mode()
    def run_multi(self, ts, merged, ko=None, first_logits=None, pos='both'):
        """Greedy continuation of C conditions at once on a tiled state; returns per condition (texts, diagnostics, first)."""
        # pos: 'both' (last prompt token and generated tokens), 'last' (last prompt token only), 'gen' (generated tokens only)
        C, P = ts['C'], ts['P']; N = len(ts['last']); pos_ = pos; self.multi = dict(C=C, layers=merged, ko=ko, first=min([L for L, m in merged.items() if m['inc'] is not None], default=-1)); self.rec = {}
        tok, att, pos, out, done, fl = ts['last'], ts['att'], ts['pos'], [], torch.zeros(N, dtype=torch.bool, device='cuda'), None; eos = torch.tensor(sorted(self.eos), device='cuda')
        try:
            for step in range(self.max_new):
                if pos_ != 'both': self.multi['layers'] = merged if (step == 0) == (pos_ == 'last') else {}
                self.klen = P + step + 1; lg = self.model(input_ids=tok, attention_mask=att, position_ids=pos, past_key_values=ts['cache'], use_cache=True, logits_to_keep=1).logits[:, -1]
                if step == 0 and first_logits is not None: fl = lg.float().log_softmax(-1)[:, first_logits].cpu().numpy()
                nx = torch.where(done, torch.full((N,), self.pad, device='cuda'), lg.argmax(-1)); out.append(nx); done = done | torch.isin(nx, eos)
                if done.all(): break
                tok = nx[:, None]; att = torch.cat([att, att.new_ones(N, 1)], 1); pos = pos + 1
        finally:
            rec = self.rec; self.multi = self.rec = None; ts['cache'].crop(P)
            if self.qwen: self.model.model.rope_deltas = None
        X = torch.stack(out, 1); txt = self.proc.batch_decode(X, skip_special_tokens=True); B = N // C; dg = {L: torch.stack(v, 1).cpu().numpy() for L, v in rec.items()}; res = []
        for c in range(C):                                      # steps after all paintings of the condition have ended are dropped
            e = torch.isin(X[c * B:(c + 1) * B], eos); n = int(torch.where(e.any(1), e.int().argmax(1) + 1, torch.full((B,), X.shape[1], device='cuda')).max())
            res.append(dict(text=txt[c * B:(c + 1) * B], diag={L: v[c * B:(c + 1) * B, :n] for L, v in dg.items()}, first=None if fl is None else fl[c * B:(c + 1) * B]))
        return res
