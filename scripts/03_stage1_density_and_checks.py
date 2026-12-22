"""Stage 1 density measures (RQ3a) from VOSviewer outputs, plus robustness and corpus checks.

Usage: python -I scripts/03_stage1_density_and_checks.py outputs/records_topics.pkl config outputs
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_pickle(sys.argv[1]); config = sys.argv[2]; outdir = sys.argv[3]
rep = df[df.is_rep]
out = {}

# network density D = 2L / (N(N-1)) and average degree 2L / N
net = pd.read_csv(f'{config}/vosviewer_network_summary.csv')
net['density'] = (2 * net.links / (net['items'] * (net['items'] - 1))).round(3)
net['avg_degree'] = (2 * net.links / net['items']).round(1)
net.loc[net.note.fillna('').str.startswith('invalid'), ['density', 'avg_degree']] = np.nan
net.to_csv(f'{outdir}/tables/stage1_network_density.csv', index=False)

# robustness: tests on the three Scopus/WoS groups only
for var in ['Methodology - GPT', 'topic']:
    s = rep[rep.group.isin(['Scopus only', 'Scopus & WoS', 'WoS only'])]
    ct = pd.crosstab(s.group, s[var]); ct = ct.loc[:, ct.sum() > 0]
    chi2, p, dof, _ = stats.chi2_contingency(ct.values, correction=False)
    out[f'subset_scopus_wos_{var}'] = dict(chi2=float(chi2), dof=int(dof), p=float(p), n=int(ct.values.sum()),
        V=float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))))

# document-type composition by group (conference share)
conf = rep['Document Type'].str.contains('Conference|Proceedings', na=False)
out['conference_share_by_group'] = conf.groupby(rep.group).mean().round(3).to_dict()

# CAAD conference proceedings in the corpus (Section 2.3)
pat = r'CAADRIA|eCAADe|ACADIA|SIGraDi|CAAD Futures|CAAD futures|Computer-Aided Architectural Design|Computer Aided Architectural Design|ASCAAD'
txt = rep['Source title'].fillna('') + ' ' + rep['Abstract'].fillna('')
caad = txt.str.contains(pat, regex=True)
out['caad_unique_records'] = int(caad.sum())
out['caad_by_group'] = rep[caad].group.value_counts().to_dict()

# Turkish-language abstracts in TR Dizin
tr = df[df.db == 'TR Dizin']
out['tr_dizin_turkish_abstracts'] = int(tr.Abstract.str.contains(r'\b(?:ve|bir|bu|ile|için|olarak)\b', regex=True).sum())

json.dump(out, open(f'{outdir}/stage1_checks.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
