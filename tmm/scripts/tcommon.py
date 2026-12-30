"""Shared settings, samples and prompts of the TMM experiments (see config/experiments_v1.yaml)."""
import os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
T = Path(__file__).resolve().parents[1]; P = T.parent
sys.path.insert(0, str(P / 'scripts'))
from common import PROMPTS, parse_style, parse_year, STYLE_NAMES  # noqa: E402
_d = lambda env, *c: Path(os.environ[env]) if env in os.environ else next((Path(x) for x in c if Path(x).exists()), Path(c[-1]))
WA_ROOT = _d('WIKIART_ROOT', P.parent / 'wikiart', P / 'images/wikiart'); WD_ROOT = _d('WIKIDATA_IMAGES', P.parent / 'wikidata_paintings/images', P / 'images/wikidata')
OLD = P / 'results' if (P / 'results/summary_full.csv').exists() else T / 'results/earlier'      # aggregates of the earlier behavioral and probing analyses
def raw_file(name):                                          # raw outputs are plain in the project and gzipped in the release
    f = T / 'results/raw' / f'{name}.jsonl'; g = f.with_suffix('.jsonl.gz'); return f if f.exists() or not g.exists() else g
MODELS = {  # tag: (hub id, n_layers, removal layers, middle layer, batch)
    'Qwen3-VL-8B-Instruct': ('Qwen/Qwen3-VL-8B-Instruct', 36, [16, 24, 32], 24, 32),
    'InternVL3-8B-hf': ('OpenGVLab/InternVL3-8B-hf', 28, [14, 21, 26], 21, 16),
    'Qwen3-VL-2B-Instruct': ('Qwen/Qwen3-VL-2B-Instruct', 28, [12, 19, 25], 19, 32),
    'Qwen3-VL-4B-Instruct': ('Qwen/Qwen3-VL-4B-Instruct', 36, [16, 24, 32], 24, 32),
    'Qwen3-VL-32B-Instruct': ('Qwen/Qwen3-VL-32B-Instruct', 64, [28, 43, 57], 43, 16),
    'InternVL3-2B-hf': ('OpenGVLab/InternVL3-2B-hf', 28, [14, 21, 26], 21, 16),
    'InternVL3-14B-hf': ('OpenGVLab/InternVL3-14B-hf', 48, [24, 36, 45], 36, 8),
    'InternVL3-38B-hf': ('OpenGVLab/InternVL3-38B-hf', 64, [32, 48, 59], 48, 4),
}
T1, T2 = 1907, 1773
AB = 'When was this painting created? A. Before {T}. B. In or after {T}. Answer only A or B.'
BA = 'When was this painting created? A. In or after {T}. B. Before {T}. Answer only A or B.'
TASKS = {'year': PROMPTS['year'], 'style': PROMPTS['style'],
         f'ab{T1}': AB.format(T=T1), f'ba{T1}': BA.format(T=T1), f'ab{T2}': AB.format(T=T2), f'ba{T2}': BA.format(T=T2),
         'copy': 'Ignore the picture and copy this number exactly: {N}. Answer with a single four-digit number only.'}

def parse(task, text):
    if task == 'style': return parse_style(text)
    if task == 'year': return parse_year(text)
    if task == 'copy':
        m = re.search(r'(?<!\d)(\d{4})(?!\d)', text); return (int(m.group(1)), 'num') if m else (None, 'fail')
    m = re.search(r'(?<![A-Za-z])([AB])(?![A-Za-z])', text.strip())
    if not m: return None, 'fail'
    early = (m.group(1) == 'A') == task.startswith('ab')     # semantic answer: 1 = before the threshold
    return int(early), 'ab'

def wikidata():
    w = pd.read_csv(P / 'data' / 'wd_sample.csv'); a = pd.read_csv(T / 'data' / 'wd_artist_audit.csv')
    assert (w.file == a.file).all()
    w['style'] = [s if how == 'exact' else None for s, how in (parse_style(str(m)) for m in w.movement)]
    w['name_disjoint'] = ~w.artist_in_wikiart; w['mapped'] = w['style'].notna()
    w['common'] = w.name_disjoint & w.mapped; w['held'] = w.name_disjoint & ~w.mapped     # held: no window removal was run on these before v10
    known = w.artist_qid.astype(str).str.fullmatch(r'Q\d+')
    w['strict'] = w.name_disjoint & ~a.overlap_alias & known
    w['cluster'] = w.artist_qid; w['copy_n'] = np.random.default_rng(0).integers(1400, 2021, len(w))
    return w

def wikiart(sub='rev_remove'):
    w = pd.read_csv(P / 'data' / f'{sub}.csv'); w['cluster'] = w.artist_slug
    ev = pd.read_csv(P / 'data' / 'eval_sample.csv')
    n = dict(zip(ev.file, np.random.default_rng(1).integers(1400, 2021, len(ev)))); w['copy_n'] = w.file.map(n)
    return w
