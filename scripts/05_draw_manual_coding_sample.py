"""Draw the stratified subsample (n = 300) for manual coding of research methodology:
at least 10 records per GPT category (or the whole category where smaller), the remaining
records allocated proportionally to category size, random seed 42.

Usage: python -I scripts/05_draw_manual_coding_sample.py data/derived/records.pkl manual_coding
Writes sample_300_ids.csv (shareable) and sample_300_coding_sheet.csv (with abstracts; keep local).
Note: if the sample used in the paper was drawn differently, keep that file and do not rerun this.
"""
import sys
import numpy as np
import pandas as pd

N, MIN_PER, SEED = 300, 10, 42
df = pd.read_pickle(sys.argv[1]); rep = df[df.is_rep]
sizes = rep['Methodology - GPT'].value_counts()
base = sizes.clip(upper=MIN_PER)
rest = N - base.sum()
extra_pool = (sizes - base)
alloc = np.floor(extra_pool / extra_pool.sum() * rest).astype(int)
left = rest - alloc.sum()
order = (extra_pool / extra_pool.sum() * rest - alloc).sort_values(ascending=False).index
alloc[order[:left]] += 1
quota = (base + alloc).clip(upper=sizes)
parts = [rep[rep['Methodology - GPT'] == c].sample(n=int(q), random_state=SEED) for c, q in quota.items()]
sample = pd.concat(parts)[['cluster', 'DOI', 'Title', 'Abstract', 'Methodology - GPT', 'GEMINI']]
for coder in ['coder1', 'coder2', 'coder3']:
    sample[coder] = ''
sample = sample.rename(columns={'cluster': 'unique_record_id'})
sample.to_csv(f'{sys.argv[2]}/sample_300_coding_sheet.csv', index=False)
sample[['unique_record_id', 'DOI', 'Methodology - GPT']].to_csv(f'{sys.argv[2]}/sample_300_ids.csv', index=False)
print(quota.to_dict(), len(sample))
