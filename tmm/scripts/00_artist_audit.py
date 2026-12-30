"""Artist-overlap audit for the Wikidata sample: resolve creator QIDs to labels and aliases (Wikidata API) and match
them against every WikiArt artist slug. Output: data/wd_creators.csv (QID, label, aliases, matched slug, rule)
and data/wd_artist_audit.csv (per painting flag). Network is only used when data/wd_creator_entities.json is absent."""
import json, re, time, unicodedata
from pathlib import Path
import pandas as pd, requests
T = Path(__file__).resolve().parents[1]; P = T.parent
wd = pd.read_csv(P / 'data' / 'wd_sample.csv'); meta = pd.read_parquet(P / 'data' / 'wikiart_meta.parquet')
cache = T / 'data' / 'wd_creator_entities.json'
if not cache.exists():
    s = requests.Session(); s.headers['User-Agent'] = 'vlm-arthistory-reproduction/1.0 (python-requests)'
    ent, q = {}, sorted(x for x in wd.artist_qid.unique() if re.fullmatch(r'Q\d+', str(x)))
    for i in range(0, len(q), 50):
        r = s.get('https://www.wikidata.org/w/api.php', params=dict(action='wbgetentities', ids='|'.join(q[i:i + 50]), props='labels|aliases|claims', format='json'), timeout=60)
        r.raise_for_status()
        for k, e in r.json()['entities'].items():
            c = e.get('claims', {})
            g = lambda p: [x['mainsnak'].get('datavalue', {}).get('value') for x in c.get(p, [])]
            ent[k] = dict(labels={l: v['value'] for l, v in e.get('labels', {}).items()}, aliases=[a['value'] for v in e.get('aliases', {}).values() for a in v],
                          wikiart_id=g('P4663') + g('P6373') , p31=[v.get('id') for v in g('P31') if isinstance(v, dict)], birth=[v.get('time') for v in g('P569') if isinstance(v, dict)])
        time.sleep(1.0)
    cache.write_text(json.dumps(ent, ensure_ascii=False))
ent = json.loads(cache.read_text())
def nk(s):
    s = unicodedata.normalize('NFKD', str(s)); s = ''.join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r'[^a-z ]', ' ', s.replace('-', ' ').replace('_', ' ')).split()
slugs = meta.groupby('artist_slug').size(); full = {}; sortd = {}
for a in slugs.index:
    t = nk(a); full.setdefault(''.join(t), a); sortd.setdefault(' '.join(sorted(t)), a)
rows = []
for q in wd.artist_qid.unique():
    e = ent.get(q, {}); names = list(dict.fromkeys(list(e.get('labels', {}).values()) + e.get('aliases', [])))
    hit = rule = None
    for n in names:
        t = nk(n)
        if len(''.join(t)) < 4: continue
        if ''.join(t) in full: hit, rule = full[''.join(t)], 'exact label/alias'; break
        if len(t) > 1 and ' '.join(sorted(t)) in sortd: hit, rule = sortd[' '.join(sorted(t))], 'reordered label/alias'; break
    rows.append(dict(artist_qid=q, label=e.get('labels', {}).get('en') or next(iter(e.get('labels', {}).values()), ''), n_names=len(names),
                     is_human='Q5' in e.get('p31', []), slug=hit, rule=rule))
C = pd.DataFrame(rows); C.to_csv(T / 'data' / 'wd_creators.csv', index=False)
w = wd.merge(C, on='artist_qid', how='left'); w['overlap_name'] = w.artist_in_wikiart; w['overlap_alias'] = w.slug.notna()
w[['file', 'artist_qid', 'label', 'is_human', 'overlap_name', 'overlap_alias', 'slug', 'rule']].to_csv(T / 'data' / 'wd_artist_audit.csv', index=False)
print(pd.crosstab(w.overlap_name, w.overlap_alias)); print('non-human / unresolved creators', (~C.is_human).sum(), w[~w.is_human].groupby(['artist_qid', 'label']).size().sort_values(ascending=False).head(8))
x = w[~w.overlap_name & w.overlap_alias]; print(x.groupby(['label', 'slug', 'rule']).size().sort_values(ascending=False).head(40).to_string())
