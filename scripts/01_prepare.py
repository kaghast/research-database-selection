"""Step 1: load the merged export, deduplicate (DOI + normalised title) and
assign each unique record to one of five mutually exclusive database groups.

Usage: python -I scripts/01_prepare.py data/raw/merged_exports.csv data/derived/records.pkl
"""
import re, sys, json
import pandas as pd
import numpy as np

src = sys.argv[1]
out = sys.argv[2]
df = pd.read_csv(src, sep=';', low_memory=False, encoding='utf-8-sig')
df['db'] = df['Source'].map({'Scopus': 'Scopus', 'WOS': 'WoS',
                            'Avery Index to Architectural Periodicals': 'Avery',
                            'TR Dizin': 'TR Dizin'})
df['year'] = pd.to_numeric(df['Year'].astype(str).str[:4], errors='coerce')
df['rid'] = np.arange(len(df))

def norm_doi(x):
    if not isinstance(x, str) or not x.strip():
        return None
    x = x.strip().lower()
    x = re.sub(r'^https?://(dx\.)?doi\.org/', '', x)
    x = x.replace('doi:', '').strip()
    return x or None

def norm_title(x):
    if not isinstance(x, str):
        return None
    t = re.sub(r'[^0-9a-z]', '', x.lower())
    return t if len(t) >= 20 else None

df['doi_n'] = df['DOI'].map(norm_doi)
df['title_n'] = df['Title'].map(norm_title)

# union-find over DOI and normalised title
parent = list(range(len(df)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra
for key in ['doi_n', 'title_n']:
    for _, idx in df.dropna(subset=[key]).groupby(key)['rid']:
        idx = list(idx)
        for j in idx[1:]:
            union(idx[0], j)
df['cluster'] = [find(i) for i in range(len(df))]

# duplicates within the same database
within = (df.groupby(['cluster', 'db']).size() - 1).clip(lower=0).sum()

sets = df.groupby('cluster')['db'].agg(lambda s: frozenset(s))
def group(s):
    if 'Avery' in s:
        return 'Avery'
    if 'Scopus' in s and 'WoS' in s:
        return 'Scopus & WoS'
    if 'Scopus' in s:
        return 'Scopus only'
    if 'WoS' in s:
        return 'WoS only'
    return 'TR Dizin only'
grp = sets.map(group)
df['group'] = df['cluster'].map(grp)

# representative record per cluster: prefer Scopus, WoS, TR Dizin, Avery
pri = {'Scopus': 0, 'WoS': 1, 'TR Dizin': 2, 'Avery': 3}
df['pri'] = df['db'].map(pri)
rep = df.sort_values(['cluster', 'pri', 'rid']).drop_duplicates('cluster')
df['is_rep'] = df['rid'].isin(rep['rid'])

stats = {
    'exported': int(len(df)),
    'exported_by_db': df['db'].value_counts().to_dict(),
    'unique': int(df['cluster'].nunique()),
    'duplicates': int(len(df) - df['cluster'].nunique()),
    'within_db_duplicates': int(within),
    'unique_by_db': df.drop_duplicates(['cluster', 'db'])['db'].value_counts().to_dict(),
    'groups': rep['group'].value_counts().to_dict(),
    'wos_unique_also_scopus': int(sum(1 for s in sets if 'WoS' in s and 'Scopus' in s)),
    'wos_unique': int(sum(1 for s in sets if 'WoS' in s)),
    'avery_overlap': int(sum(1 for s in sets if 'Avery' in s and ('Scopus' in s or 'WoS' in s))),
    'tr_overlap': int(sum(1 for s in sets if 'TR Dizin' in s and len(s) > 1)),
    'unique_2026': int((rep['year'] == 2026).sum()),
}
df.drop(columns=['pri']).to_pickle(out)
print(json.dumps(stats, indent=1, default=str))
