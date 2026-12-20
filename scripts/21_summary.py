"""Collect results/eval__*__full.json into results/summary_full.csv."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
cols = ['style_acc', 'style_bacc', 'err_time_dist_median', 'rand_wrong_time_dist_median', 'year_mae', 'year_medae',
        'year_within10', 'year_within25', 'year_same_century', 'consistency_iqr', 'style_parse_fail', 'year_parse_fail']
rows = []
for p in sorted((ROOT / 'results').glob('eval__*__full.json')):
    r = json.loads(p.read_text()); r['model'] = p.name.split('__')[1]
    rows.append({c: r.get(c) for c in ['model'] + cols})
df = pd.DataFrame(rows).round(3)
df.to_csv(ROOT / 'results' / 'summary_full.csv', index=False)
print(df.to_string(index=False))
