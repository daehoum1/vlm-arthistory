"""Download the 3,623 Wikidata/Wikimedia Commons paintings listed in data/wd_sample.csv.
As in the study, each image is requested as a 500-pixel-wide rendition (Special:FilePath?width=500).

Images are saved as images/wikidata/<path> (or under $WIKIDATA_IMAGES). Existing files are skipped.
Please respect the Wikimedia User-Agent policy: set WIKIMEDIA_UA to a string identifying you, e.g.
  export WIKIMEDIA_UA="vlm-arthistory-reproduction (your-email@example.org)"
"""
import os, sys, time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('WIKIDATA_IMAGES', ROOT / 'images' / 'wikidata'))
UA = os.environ.get('WIKIMEDIA_UA')

def main():
    if not UA:
        sys.exit('Set WIKIMEDIA_UA (see the docstring) before downloading.')
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / 'data' / 'wd_sample.csv')
    s = requests.Session(); s.headers['User-Agent'] = UA
    fails = []
    for i, r in enumerate(df.itertuples()):
        dst = OUT / r.path
        if dst.exists():
            continue
        url = r.image_url.replace('http://', 'https://') + '?width=500'
        for attempt in range(3):
            try:
                resp = s.get(url, timeout=60)
                resp.raise_for_status(); dst.write_bytes(resp.content); break
            except Exception as e:  # back off and retry; report persistent failures at the end
                if attempt == 2: fails.append((r.file, str(e)))
                time.sleep(10 * (attempt + 1))
        time.sleep(0.5)
        if i % 200 == 0:
            print(f'{i}/{len(df)}', flush=True)
    print('done;', len(fails), 'failures')
    for f in fails[:20]:
        print(*f)

if __name__ == '__main__':
    main()
