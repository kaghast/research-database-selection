"""Stage 2: categorical comparison of methodology, topics and keywords (H1-H3),
RQ2a sensitivity, RQ3a concentration and RQ3b agreement measures.

Usage: python -I scripts/02_stage2_statistics.py data/derived/records.pkl outputs config
"""
import re, sys, json, itertools, collections
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score, silhouette_score, adjusted_rand_score

rng = np.random.default_rng(42)
df = pd.read_pickle(sys.argv[1])
outdir = sys.argv[2]
R = {}

GROUPS = ['Scopus only', 'Scopus & WoS', 'WoS only', 'Avery', 'TR Dizin only']
DBS = ['WoS', 'Scopus', 'Avery', 'TR Dizin']

# ---------- keyword normalisation ----------
CONFIG = sys.argv[3] if len(sys.argv) > 3 else 'config'
MERGE = pd.read_csv(f'{CONFIG}/keyword_dictionary.csv')[['pattern', 'normalised_keyword']].values.tolist()
MERGE = [(re.compile(p), t) for p, t in MERGE]
def norm_kw(k):
    k = re.sub(r'\s+', ' ', k.strip().lower())
    for p, t in MERGE:
        if p.match(k):
            return t
    return k
def kwset(s):
    if not isinstance(s, str):
        return []
    return sorted({norm_kw(k) for k in s.split(';') if k.strip()})
df['kw'] = df['Author Keywords'].map(kwset)

rep = df[df.is_rep].copy().reset_index(drop=True)

# ---------- helpers ----------
def chi_block(groups, cats, n_perm, label):
    """groups, cats: arrays per record (one category per record)."""
    ct = pd.crosstab(pd.Series(groups, name='group'), pd.Series(cats, name='cat'))
    ct = ct.loc[[g for g in GROUPS if g in ct.index]]
    chi2, p, dof, exp = stats.chi2_contingency(ct.values, correction=False)
    n = ct.values.sum(); r, c = ct.shape
    V = np.sqrt(chi2 / (n * (min(r, c) - 1)))
    # permutation p (shuffle group labels across records)
    g_codes = pd.Categorical(groups, categories=list(ct.index)).codes
    c_codes = pd.Categorical(cats, categories=list(ct.columns)).codes
    rs, cs = ct.values.sum(1), ct.values.sum(0)
    E = np.outer(rs, cs) / n
    def stat(gc):
        m = np.zeros((r, c)); np.add.at(m, (gc, c_codes), 1)
        return ((m - E) ** 2 / E).sum()
    obs = stat(g_codes)
    cnt = 0
    for _ in range(n_perm):
        if stat(rng.permutation(g_codes)) >= obs - 1e-9:
            cnt += 1
    pperm = (cnt + 1) / (n_perm + 1)
    # adjusted standardised residuals
    O = ct.values
    adj = (O - E) / np.sqrt(E * (1 - rs[:, None] / n) * (1 - cs[None, :] / n))
    crit = stats.norm.ppf(1 - 0.05 / (2 * r * c))
    res = pd.DataFrame(adj, index=ct.index, columns=ct.columns)
    out = dict(label=label, n=int(n), chi2=float(chi2), dof=int(dof), p=float(p), p_perm=float(pperm),
               V=float(V), df_star=int(min(r, c) - 1), pct_exp_lt5=float((exp < 5).mean() * 100),
               crit=float(crit))
    sig = []
    for g in res.index:
        for cat in res.columns:
            if abs(res.loc[g, cat]) > crit:
                sig.append(dict(group=g, cat=str(cat), z=round(float(res.loc[g, cat]), 2),
                                obs=int(ct.loc[g, cat]), pct=round(100 * ct.loc[g, cat] / ct.loc[g].sum(), 1)))
    out['sig_cells'] = sorted(sig, key=lambda d: -abs(d['z']))
    shares = (ct.div(ct.sum(1), axis=0) * 100).round(1)
    return out, ct, shares, res.round(2)

def cohen_benchmark(V, dfs):
    small, med, large = 0.1 / np.sqrt(dfs), 0.3 / np.sqrt(dfs), 0.5 / np.sqrt(dfs)
    return 'large' if V >= large else 'medium' if V >= med else 'small' if V >= small else 'negligible'

# ---------- H1 methodology ----------
R['H1_gpt'], ct1, sh1, res1 = chi_block(rep.group.values, rep['Methodology - GPT'].values, 10000, 'Methodology (GPT)')
R['H1_gemini'], ct1g, sh1g, _ = chi_block(rep.group.values, rep['GEMINI'].values, 10000, 'Methodology (Gemini)')
for k in ['H1_gpt', 'H1_gemini']:
    R[k]['benchmark'] = cohen_benchmark(R[k]['V'], R[k]['df_star'])
sh1.to_csv(f'{outdir}/tables/H1_shares.csv'); ct1.to_csv(f'{outdir}/tables/H1_counts.csv'); res1.to_csv(f'{outdir}/tables/H1_resid.csv')
sh1g.to_csv(f'{outdir}/tables/H1g_shares.csv')

# model agreement via families
_cw = pd.read_csv(f'{CONFIG}/methodology_crosswalk.csv')
FAM_GPT = dict(_cw[_cw.classifier == 'GPT'][['label', 'family']].values)
FAM_GEM = dict(_cw[_cw.classifier == 'Gemini'][['label', 'family']].values)
fg = rep['Methodology - GPT'].map(FAM_GPT); fm = rep['GEMINI'].map(FAM_GEM)
ok = fg.notna() & fm.notna()
k_all = cohen_kappa_score(fg[ok], fm[ok]); agree_all = (fg[ok] == fm[ok]).mean()
both = ok & ~fg.isin(['Conceptual/framework', 'Comparative/mixed'])
k_sub = cohen_kappa_score(fg[both], fm[both]); agree_sub = (fg[both] == fm[both]).mean()
R['kappa'] = dict(n_all=int(ok.sum()), kappa_all=float(k_all), agree_all=float(agree_all),
                  n_sub=int(both.sum()), kappa_sub=float(k_sub), agree_sub=float(agree_sub),
                  unmapped_gpt=int(fg.isna().sum()), unmapped_gem=int(fm.isna().sum()))
rep['fam_gpt'] = fg
R['H1_family'], ctf, shf, resf = chi_block(rep.group.values, rep['fam_gpt'].values, 10000, 'Methodology family (GPT)')
R['H1_family']['benchmark'] = cohen_benchmark(R['H1_family']['V'], R['H1_family']['df_star'])
shf.to_csv(f'{outdir}/tables/H1fam_shares.csv')

# ---------- H2 topics ----------
def clean_abs(a):
    a = a if isinstance(a, str) else ''
    a = re.split(r'\u00a9|\(c\) \d{4}|Copyright \d{4}', a)[0]
    return a
def text_of(r):
    return f"{r['Title']} {clean_abs(r['Abstract'])} {' '.join(r['kw'])}"
docs = rep.apply(text_of, axis=1)
vec = TfidfVectorizer(stop_words='english', min_df=5, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True)
X = vec.fit_transform(docs)
terms = np.array(vec.get_feature_names_out())
km = KMeans(n_clusters=10, n_init=10, random_state=42).fit(X)
rep['topic'] = km.labels_
idx = rng.choice(X.shape[0], 3000, replace=False)
sil = {}
for k in [6, 8, 10, 12, 14]:
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    sil[k] = float(silhouette_score(X[idx], lab[idx], metric='cosine'))
seeds = [KMeans(n_clusters=10, n_init=10, random_state=s).fit_predict(X) for s in [1, 2, 3, 4, 5]]
aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(seeds, 2)]
top_terms = {}
for t in range(10):
    order = km.cluster_centers_[t].argsort()[::-1][:12]
    top_terms[t] = list(terms[order])
R['topics_quality'] = dict(silhouette=sil, ari_mean=float(np.mean(aris)), ari_min=float(min(aris)),
                           ari_max=float(max(aris)), sizes=rep.topic.value_counts().sort_index().to_dict(),
                           top_terms=top_terms, n_features=int(X.shape[1]))
R['H2'], ct2, sh2, res2 = chi_block(rep.group.values, rep.topic.values, 10000, 'Topic cluster')
R['H2']['benchmark'] = cohen_benchmark(R['H2']['V'], R['H2']['df_star'])
sh2.to_csv(f'{outdir}/tables/H2_shares.csv'); ct2.to_csv(f'{outdir}/tables/H2_counts.csv'); res2.to_csv(f'{outdir}/tables/H2_resid.csv')

# ---------- H3 keywords (Scopus/WoS groups; record-level permutation) ----------
kg = ['Scopus only', 'Scopus & WoS', 'WoS only']
sub = rep[rep.group.isin(kg) & (rep.kw.str.len() > 0)].reset_index(drop=True)
cnt = collections.Counter(k for ks in sub.kw for k in ks)
top20 = [k for k, _ in cnt.most_common(20)]
def kw_cats(ks):
    c = [k if k in top20 else 'other' for k in ks]
    return c
rows = [(g, c) for g, ks in zip(sub.group, sub.kw) for c in kw_cats(ks)]
ctk = pd.crosstab(pd.Series([r[0] for r in rows]), pd.Series([r[1] for r in rows]))
ctk = ctk.loc[kg, top20 + ['other']]
chi2k, pk, dofk, expk = stats.chi2_contingency(ctk.values, correction=False)
nk = ctk.values.sum(); Vk = np.sqrt(chi2k / (nk * (min(ctk.shape) - 1)))
# record-level permutation
cat_index = {c: i for i, c in enumerate(top20 + ['other'])}
rec_vecs = np.zeros((len(sub), len(cat_index)))
for i, ks in enumerate(sub.kw):
    for c in kw_cats(ks):
        rec_vecs[i, cat_index[c]] += 1
gcodes = pd.Categorical(sub.group, categories=kg).codes
Ek = np.outer(ctk.values.sum(1), ctk.values.sum(0)) / nk
def kstat(gc):
    m = np.vstack([rec_vecs[gc == j].sum(0) for j in range(3)])
    rs = m.sum(1); E = np.outer(rs, m.sum(0)) / m.sum()
    return ((m - E) ** 2 / E).sum()
obs = kstat(gcodes); c = 0
for _ in range(5000):
    if kstat(rng.permutation(gcodes)) >= obs - 1e-9:
        c += 1
rsk, csk = ctk.values.sum(1), ctk.values.sum(0)
adjk = (ctk.values - Ek) / np.sqrt(Ek * (1 - rsk[:, None] / nk) * (1 - csk[None, :] / nk))
critk = stats.norm.ppf(1 - 0.05 / (2 * ctk.size))
resk = pd.DataFrame(adjk, index=kg, columns=ctk.columns).round(2)
sigk = [dict(group=g, cat=cc, z=float(resk.loc[g, cc])) for g in kg for cc in ctk.columns if abs(resk.loc[g, cc]) > critk]
# Jaccard of top-20 per group
tops = {}
for g in kg:
    cc = collections.Counter(k for ks in sub[sub.group == g].kw for k in ks)
    tops[g] = [k for k, _ in cc.most_common(20)]
jac = {f'{a} vs {b}': len(set(tops[a]) & set(tops[b])) / len(set(tops[a]) | set(tops[b])) for a, b in itertools.combinations(kg, 2)}
R['H3'] = dict(n_mentions=int(nk), n_records=int(len(sub)), chi2=float(chi2k), dof=int(dofk), p=float(pk),
               p_perm=float((c + 1) / 5001), V=float(Vk), df_star=int(min(ctk.shape) - 1),
               benchmark=cohen_benchmark(Vk, min(ctk.shape) - 1), pct_exp_lt5=float((expk < 5).mean() * 100),
               crit=float(critk), sig_cells=sorted(sigk, key=lambda d: -abs(d['z'])), top20=top20,
               group_top20=tops, jaccard_top20=jac, records_without_kw=int((rep.group.isin(kg) & (rep.kw.str.len() == 0)).sum()))
(ctk.div(ctk.sum(axis=1), axis=0) * 100).round(2).to_csv(f'{outdir}/tables/H3_shares.csv'); resk.to_csv(f'{outdir}/tables/H3_resid.csv')

# ---------- RQ2a sensitivity: spread of shares across groups ----------
def spread(sh):
    s = sh.drop(index=[g for g in sh.index if g not in GROUPS])
    return (s.max() - s.min()).sort_values(ascending=False).round(1).to_dict()
R['spread_method'] = spread(sh1)
R['spread_topic'] = {str(k): v for k, v in spread(sh2).items()}

# ---------- RQ3b agreement on full exports ----------
topic_of_cluster = dict(zip(rep.cluster, rep.topic))
df['topic'] = df.cluster.map(topic_of_cluster)
def jsd(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum(); m = (p + q) / 2
    def kl(a, b):
        mask = a > 0
        return (a[mask] * np.log2(a[mask] / b[mask])).sum()
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
def agreement(var, dbs):
    full = df.drop_duplicates(['cluster', 'db'])
    tab = pd.crosstab(full.db, full[var]).loc[dbs]
    sh = tab.div(tab.sum(axis=1), axis=0)
    out = {'top5': {}, 'pairs': []}
    for d in dbs:
        out['top5'][d] = [str(x) for x in sh.loc[d].sort_values(ascending=False).index[:5]]
        out.setdefault('top1', {})[d] = (str(sh.loc[d].idxmax()), round(float(sh.loc[d].max() * 100), 1))
    for a, b in itertools.combinations(dbs, 2):
        rho = stats.spearmanr(sh.loc[a], sh.loc[b]).statistic
        j = len(set(out['top5'][a]) & set(out['top5'][b])) / len(set(out['top5'][a]) | set(out['top5'][b]))
        out['pairs'].append(dict(pair=f'{a}–{b}', rho=round(float(rho), 2), jac5=round(j, 2),
                                 jsd=round(float(jsd(sh.loc[a], sh.loc[b])), 3)))
    # thematic concentration: normalised entropy and HHI
    ent = {}
    for d in dbs:
        p = sh.loc[d].values; p = p[p > 0]
        ent[d] = dict(norm_entropy=round(float(-(p * np.log(p)).sum() / np.log(sh.shape[1])), 3),
                      hhi=round(float((sh.loc[d].values ** 2).sum()), 3), n=int(tab.loc[d].sum()))
    out['concentration'] = ent
    (sh * 100).round(1).to_csv(f"{outdir}/tables/full_{var.split()[0].lower()}_shares.csv")
    return out
R['RQ3b_method'] = agreement('Methodology - GPT', DBS)
R['RQ3b_topic'] = agreement('topic', DBS)
# keywords on full exports (WoS, Scopus, TR Dizin)
kdb = {}
full = df.drop_duplicates(['cluster', 'db'])
for d in ['WoS', 'Scopus', 'TR Dizin']:
    cc = collections.Counter(k for ks in full[full.db == d].kw for k in ks)
    kdb[d] = cc
union = sorted(set().union(*[set(k for k, _ in kdb[d].most_common(20)) for d in kdb]))
kp = []
for a, b in itertools.combinations(kdb, 2):
    ta = set(k for k, _ in kdb[a].most_common(20)); tb = set(k for k, _ in kdb[b].most_common(20))
    va = [kdb[a][k] for k in union]; vb = [kdb[b][k] for k in union]
    kp.append(dict(pair=f'{a}–{b}', rho=round(float(stats.spearmanr(va, vb).statistic), 2),
                   jac20=round(len(ta & tb) / len(ta | tb), 2), jsd=round(float(jsd(np.array(va) + 1e-12, np.array(vb) + 1e-12)), 3)))
R['RQ3b_kw'] = dict(pairs=kp, top10={d: kdb[d].most_common(10) for d in kdb},
                    kw_coverage={d: float((full[full.db == d].kw.str.len() > 0).mean()) for d in DBS})

# metadata completeness for RQ2b
R['metadata'] = {d: dict(abstract_mean_chars=float(full[full.db == d].Abstract.str.len().mean()),
                         kw=float((full[full.db == d].kw.str.len() > 0).mean()),
                         doi=float(full[full.db == d].DOI.notna().mean()),
                         n=int((full.db == d).sum())) for d in DBS}
# Turkish-language records in TR Dizin
tr = full[full.db == 'TR Dizin']
R['tr_turkish_abstracts'] = int(tr.Abstract.str.contains(r'[çğışöüÇĞİŞÖÜ]').sum())
R['doc_types'] = {d: full[full.db == d]['Document Type'].value_counts().head(4).to_dict() for d in DBS}

df.to_pickle(f'{outdir}/records_topics.pkl')
json.dump(R, open(f'{outdir}/stage2.json', 'w'), indent=1, default=str)
print('done')
