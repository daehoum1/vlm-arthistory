"""Build WikiArt metadata with creation year parsed from filenames, plus a Wikidata cross-check.

Output: data/wikiart_meta.parquet  (file, style, artist_slug, year, year_rule, wd_year)
        docs/YEAR_PARSING.md stats are printed; copy into the doc.
"""
import os
import re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WA = Path(os.environ.get('WIKIART_ROOT', Path(__file__).resolve().parents[1] / 'images' / 'wikiart'))
WD_OVERLAP = os.environ.get('WIKIDATA_OVERLAP')  # optional image-level WikiArt-Wikidata matches
YMIN, YMAX = 1200, 2025

# trailing year, optionally followed by "-N" (N<=2 digits, image index) and/or "(N)" (duplicate marker)
TRAIL = re.compile(r'(?:^|[^0-9])(\d{4})(?:-\d{1,2})?$')

def parse(stem: str):
    s = re.sub(r'\(\d+\)$', '', stem)
    title = s.split('_', 1)[1] if '_' in s else s
    m = TRAIL.search(title)
    if not m:
        return None, 'none'
    y = int(m.group(1))
    if not (YMIN <= y <= YMAX):
        return None, 'out_of_range'
    return y, 'trailing'

def main():
    df = pd.read_csv(WA / 'wclasses.csv')
    df['style'] = df.file.str.split('/').str[0]
    stem = df.file.str.split('/').str[1].str.rsplit('.', n=1).str[0]
    df['artist_slug'] = stem.str.split('_').str[0]
    parsed = stem.map(parse)
    df['year'] = parsed.str[0].astype('Int64')
    df['year_rule'] = parsed.str[1]

    # Wikidata cross-check where an image-level WikiArt match exists
    if WD_OVERLAP and Path(WD_OVERLAP).exists():
        ov = pd.read_parquet(WD_OVERLAP)
        ov = ov[ov.wa_match.notna()].copy()
        ov['wd_year'] = pd.to_numeric(ov.inception.str[:4], errors='coerce').astype('Int64')
        ov = ov.drop_duplicates('wa_match')[['wa_match', 'wd_year', 'pid']]
        df = df.merge(ov, left_on='file', right_on='wa_match', how='left').drop(columns='wa_match')
    else:  # the released data/wikiart_meta.parquet already contains these columns
        df['wd_year'] = pd.array([pd.NA] * len(df), dtype='Int64'); df['pid'] = None

    # 769 filenames in wclasses.csv are mojibake; resolve to on-disk names by an ASCII key within the style folder
    key = lambda x: re.sub(r'[^a-z0-9]', '', x.encode('ascii', 'ignore').decode().lower())
    idx = {}
    for st in df['style'].unique():
        for f in os.listdir(WA / st):
            idx.setdefault((st, key(f)), []).append(f'{st}/{f}')
    def resolve(f):
        if (WA / f).exists():
            return f
        st, name = f.split('/', 1)
        c = idx.get((st, key(name)), [])
        return c[0] if len(c) == 1 else None
    df['path'] = df.file.map(resolve)
    print('unresolved paths:', int(df.path.isna().sum()))

    out = ROOT / 'data' / 'wikiart_meta.parquet'
    df.to_parquet(out, index=False)

    n = len(df); ny = df.year.notna().sum()
    print(f'images {n}; with year {ny} ({ny/n:.1%}); rules:', df.year_rule.value_counts().to_dict())
    both = df[df.year.notna() & df.wd_year.notna()]
    d = (both.year - both.wd_year).abs()
    print(f'wikidata cross-check n={len(both)}: exact {(d==0).mean():.1%}, <=1y {(d<=1).mean():.1%}, '
          f'<=5y {(d<=5).mean():.1%}, >20y {(d>20).mean():.1%}')
    print(both.loc[d > 20, ['file', 'year', 'wd_year']].head(15).to_string())
    q = df.groupby('style').year.describe(percentiles=[.01, .25, .5, .75, .99])
    print(q[['count', 'min', '1%', '25%', '50%', '75%', '99%', 'max']].round(0).to_string())

if __name__ == '__main__':
    main()
