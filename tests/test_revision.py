"""Unit tests for revision-1 components (run: python -m pytest -q tests/test_revision.py)."""
import importlib, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.modules['torchaudio'] = None
from common import parse_year, parse_style
I = importlib.import_module('63_intervene')

class FakeLayer(torch.nn.Module):
    def __init__(self, idx): super().__init__(); self.layer_idx = idx; self._active = True
    def forward(self, h): return (h,)

def _spec(mode, pos, strength, u, mu, B, T, imgmask=None):
    return dict(mode=mode, pos=pos, strength=strength, u={0: u.expand(B, -1)}, mu={0: mu.expand(B, -1)},
                nbar={0: torch.full((B,), 10.0)}, imgmask=imgmask if imgmask is not None else torch.zeros(B, T, dtype=torch.bool))

def test_removal_zeroes_centred_projection():
    torch.manual_seed(0); B, T, d = 2, 5, 8
    u = torch.nn.functional.normalize(torch.randn(1, d), dim=1); mu = torch.randn(1, d)
    h = torch.randn(B, T, d); hook = I.Hook(); hook.spec = _spec('remove', 'all', 1.0, u, mu, B, T)
    h2 = hook(FakeLayer(0), None, (h,))[0]
    assert torch.allclose(((h2 - mu) * u).sum(-1), torch.zeros(B, T), atol=1e-5)
    hook.spec = _spec('remove', 'all', 0.5, u, mu, B, T)
    h3 = hook(FakeLayer(0), None, (h,))[0]
    assert torch.allclose(((h3 - mu) * u).sum(-1), 0.5 * ((h - mu) * u).sum(-1), atol=1e-5)

def test_add_positions():
    B, T, d = 2, 4, 6
    u = torch.zeros(1, d); u[0, 0] = 1; mu = torch.zeros(1, d); h = torch.zeros(B, T, d); hook = I.Hook()
    hook.spec = _spec('add', 'last', 0.5, u, mu, B, T)
    h2 = hook(FakeLayer(0), None, (h,))[0]
    assert h2[:, -1, 0].eq(5.0).all() and h2[:, :-1].abs().sum() == 0
    hook.spec = _spec('add', 'gen', 0.5, u, mu, B, T)          # prefill (T>1): untouched
    assert hook(FakeLayer(0), None, (h,))[0].abs().sum() == 0
    h1 = torch.zeros(B, 1, d)                                    # decoding step: added
    assert hook(FakeLayer(0), None, (h1,))[0][:, 0, 0].eq(5.0).all()
    hook.spec = _spec('add', 'prompt', 0.5, u, mu, B, T)        # decoding step: untouched
    assert hook(FakeLayer(0), None, (h1,))[0].abs().sum() == 0
    m = torch.zeros(B, T, dtype=torch.bool); m[:, 1] = True
    hook.spec = _spec('add', 'image', 0.5, u, mu, B, T, m)
    h2 = hook(FakeLayer(0), None, (h,))[0]
    assert h2[:, 1, 0].eq(5.0).all() and h2[:, [0, 2, 3]].abs().sum() == 0

def test_inactive_layer_untouched():
    B, T, d = 1, 3, 4; u = torch.ones(1, d) / 2; hook = I.Hook(); hook.spec = _spec('add', 'all', 1.0, u, torch.zeros(1, d), B, T)
    lay = FakeLayer(0); lay._active = False; h = torch.zeros(B, T, d)
    assert hook(lay, None, (h,))[0].abs().sum() == 0

def test_parsers():
    assert parse_year('1884')[0] == 1884 and parse_year('the 1880s')[0] == 1885
    assert parse_year('16th century')[0] == 1550 and parse_year('unknown')[0] is None
    assert parse_style('Post-Impressionism')[0] == 'Post_Impressionism'
    assert parse_style('Mannerism (Late Renaissance)')[0] == 'Mannerism_Late_Renaissance'

def test_folds_artist_disjoint():
    p = Path(__file__).resolve().parents[1] / 'results' / 'directions' / 'Qwen3-VL-8B-Instruct.npz'
    if not p.exists(): return
    import pandas as pd
    z = np.load(p, allow_pickle=True)
    ev = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'eval_sample.csv').set_index('file').loc[z['files']]
    g = pd.DataFrame({'a': ev.artist_slug.values, 'f': z['fold']}).groupby('a').f.nunique()
    assert (g == 1).all()

def test_lastgen_positions():
    B, T, d = 2, 4, 3
    u = torch.zeros(1, d); u[0, 0] = 1; mu = torch.zeros(1, d); hook = I.Hook()
    hook.spec = _spec('add', 'lastgen', 0.5, u, mu, B, T)
    h2 = hook(FakeLayer(0), None, (torch.zeros(B, T, d),))[0]
    assert h2[:, -1, 0].eq(5.0).all() and h2[:, :-1].abs().sum() == 0
    assert hook(FakeLayer(0), None, (torch.zeros(B, 1, d),))[0][:, 0, 0].eq(5.0).all()
