"""Revision 1 (R2.1): data-integrity audit. Writes results/rev1/data_audit.json and prints a summary."""
import os
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
m = pd.read_parquet(ROOT / 'data' / 'wikiart_meta.parquet'); ev = pd.read_csv(ROOT / 'data' / 'eval_sample.csv')
wd = pd.read_csv(ROOT / 'data' / 'wd_sample.csv'); ov = pd.read_parquet(os.environ['WIKIDATA_OVERLAP'])  # optional input, see README
A = {}
A['wikiart_images'] = len(m); A['wikiart_styles'] = m['style'].nunique(); A['dated'] = int(m.year.notna().sum())
A['dated_share'] = float(m.year.notna().mean()); A['year_rule_counts'] = m.year_rule.value_counts().to_dict()
d = m[m.year.notna()]
st = pd.read_csv(ROOT / 'data' / 'style_time.csv', index_col=0)
out = d[(d.year < d['style'].map(st.p01)) | (d.year > d['style'].map(st.p99))]
A['style_outliers_removed'] = len(out)
A['eval_images'] = len(ev); A['eval_artists'] = ev.artist_slug.nunique(); A['eval_styles'] = ev['style'].nunique()
A['eval_dup_files'] = int(ev.file.duplicated().sum())
# same artwork, several files: same artist + same normalised title stem within the eval sample
stem = ev.file.str.split('/').str[1].str.replace(r'(\(\d+\))?\.jpg$', '', regex=True).str.replace(r'-\d+$', '', regex=True)
A['eval_same_artist_title_groups'] = int((stem.duplicated(keep=False)).sum())
# cross-style duplicates (same file name in two style folders) in full WikiArt
base = m.file.str.split('/').str[1]
A['wikiart_filename_in_multiple_styles'] = int(base.duplicated(keep=False).sum())
A['eval_filename_in_multiple_styles'] = int(ev.file.str.split('/').str[1].isin(base[base.duplicated(keep=False)]).sum())
A['eval_wd_checked'] = int(ev.wd_year.notna().sum())
w = ev[ev.wd_year.notna()]; A['eval_wd_exact'] = float((w.wd_year == w.year).mean()) if len(w) else None
# Wikidata sample
A['wd_images'] = len(wd); A['wd_artists'] = int(wd.artist_qid.nunique())
A['wd_placeholder_x50'] = int(wd.placeholder_year.sum())
A['wd_maxcos_thresholds'] = {str(t): int((ov[ov.wa_match.isna()].max_cos < t).sum()) for t in [0.85, 0.88, 0.90, 0.92, 0.95, 0.98]}
# artist overlap WikiArt <-> Wikidata sample by normalised name
norm = lambda s: re.sub(r'[^a-z]', '', str(s).lower())
wa_art = set(m.artist_slug.map(lambda s: norm(s.replace('-', ''))))
wd_norm = wd.creator_label.map(norm)
A['wd_images_artist_in_wikiart'] = int(wd_norm.isin(wa_art).sum())
A['wd_artists_in_wikiart'] = int(wd_norm[wd_norm.isin(wa_art)].nunique())
ev_art = set(ev.artist_slug.map(lambda s: norm(s.replace('-', ''))))
A['wd_images_artist_in_eval_sample'] = int(wd_norm.isin(ev_art).sum())
A['wd_images_artist_not_in_wikiart'] = int((~wd_norm.isin(wa_art)).sum())
(ROOT / 'results' / 'rev1').mkdir(exist_ok=True, parents=True)
json.dump(A, open(ROOT / 'results' / 'rev1' / 'data_audit.json', 'w'), indent=1, default=str)
print(json.dumps(A, indent=1, default=str))
