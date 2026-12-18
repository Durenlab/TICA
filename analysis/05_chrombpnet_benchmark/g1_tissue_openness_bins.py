"""g1 (2026-11-11, Hui item 1): redo the 'Version 2' binned decomposition of followup_1110/f1, but bin by TISSUE openness instead of the
mean openness over the 42 ATAC samples, with more bins, and keep splitting the top bin while the location controls are still informative.

Goal: inside a bin, 'RE std alone' and 'ChromBPNet peak strength' (purple; = ChromBPNet ref-allele predicted counts, a location-only
control) should be near AUROC 0.5. Then the TICA dz x std vs ChromBPNet |logFC| comparison within bins is location-controlled.

Openness variables (one per benchmark tissue):
  obs   : observed ATAC of the variant's RE (RE = max-std overlapping RE, as in TICA) in the tissue's own sample among TICA's 42:
          liver -> rightlobeofliver_53year (data col 4). Blood: none of the 42 is blood/LCL/PBMC -> spleen_51year (col 23) as the proxy.
  cbp   : ChromBPNet predicted accessibility at the variant (ref_logcounts) of the matched model (liver_ATAC / GM12878_ATAC).
          This is the purple variable itself (base-pair resolution, true blood-lineage openness for the blood sets).
Bins: equal-number-of-POSITIVES quantile bins (K0 = 5 for eQTL, 8 for caQTL); then the top bin is split at its positive median while
  max(|AUROC_std - .5|, |AUROC_purple - .5|) > TOL and each half keeps >= MINPOS positives (max 4 extra splits).
Also: within-bin pooled AUROC (= AUROC over positive/negative pairs in the same bin; weights n_pos*n_neg) per score."""
import numpy as np, pandas as pd, glob, json, sys
from sklearn.metrics import roc_auc_score as AUC
P = '${TICA_PALMETTO}'; CB = f'{P}/plot_0707_backup/chrombpnet_benchmark'; D, R = f'{CB}/data', f'{CB}/results'
F = f'{CB}/followup_1111'
OPEN = '${TICA_HOME}/openness/GTEx_region_500_openness.bed'
LIVER_COL, SPLEEN_COL = 4, 23      # 0-based data columns (GTEx_atac42.txt order)
TOL, NREP = 0.06, 200
rng = np.random.default_rng(20261111)


def load_t(path):
    L = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2, 3, 4, 5, 7, 9], names=['c', 's', 'e', 'r', 'a', 'abs', 'std', 'mod'], dtype={'c': str})
    L.index = L.c + ':' + L.s.astype(str) + ':' + L.e.astype(str) + ':' + L.r + ':' + L.a
    return L[['abs', 'std', 'mod']][~L.index.duplicated()]


T = {'Liver': load_t(f'{P}/more_caQTL/full_data/Liver_snp_signed_modified_score.bed'), 'Whole_Blood': load_t(f'{P}/ChromBPNET_QTL/data/Whole_Blood_snp_signed_modified_score.bed')}


def cbp(m):
    fs = glob.glob(f'{R}/chrombpnet_scores_{m}.tsv.gz') or sorted(glob.glob(f'{R}/chrombpnet_scores_{m}_chunk*.tsv.gz'))
    return pd.concat([pd.read_csv(f, sep='\t', usecols=['key', 'abs_logfc', 'ref_logcounts']) for f in fs]).set_index('key')


CB_ = {'liver_ATAC': cbp('liver_ATAC'), 'GM12878_ATAC': cbp('GM12878_ATAC')}
dl = pd.read_csv(f'{CB}/sharper_features/data/_bench_delta.tsv.gz', sep='\t', header=None, usecols=[0, 1], names=['key', 're'])
rs = pd.read_csv(f'{P}/plot_0707_backup/snp_by_tissue_score/re_std.tsv', sep='\t'); rs.index = rs.re_chr + ':' + rs.re_start.astype(str) + ':' + rs.re_end.astype(str)
dl['std'] = rs['std'].reindex(dl.re).values
re_of = dl.sort_values('std', ascending=False).drop_duplicates('key').set_index('key').re
op = pd.read_csv(OPEN, sep='\t', header=None, usecols=[0, 1, 2, 3 + LIVER_COL, 3 + SPLEEN_COL])
op.index = op[0] + ':' + op[1].astype(str) + ':' + op[2].astype(str)
RE_OPEN = {'Liver': op[3 + LIVER_COL], 'Whole_Blood': op[3 + SPLEEN_COL]}
OBS_LAB = {'Liver': 'liver ATAC (observed, TICA sample)', 'Whole_Blood': 'spleen ATAC (observed; blood proxy)'}
del op

lab = pd.read_csv(f'{D}/labels_liver_caqtl.tsv.gz', sep='\t'); us = pd.read_csv(f'{D}/universe_sample.tsv.gz', sep='\t'); tk = pd.read_csv(f'{D}/labels_tenk10k_pip05.tsv.gz', sep='\t')
eq = {t: pd.read_csv(f'{D}/labels_eqtl_{t}.tsv.gz', sep='\t') for t in ['liver', 'blood']}
SETS = {'Liver eQTL': (eq['liver'][(eq['liver'].set == 'CS') & (eq['liver'].pip >= 0.5)].key, eq['liver'][eq['liver'].set == 'MAF_matched_bg'].key, 'Liver', 'liver_ATAC', 5, 40),
        'Blood eQTL': (eq['blood'][(eq['blood'].set == 'CS') & (eq['blood'].pip >= 0.5)].key, eq['blood'][eq['blood'].set == 'MAF_matched_bg'].key, 'Whole_Blood', 'GM12878_ATAC', 5, 60),
        'Liver caQTL': (lab[lab.is_pos == 1].key, lab[(lab.in_sample == 1) & (lab.is_pos == 0)].key, 'Liver', 'liver_ATAC', 8, 400),
        'TenK10K PBMC caQTL': (tk.key, us.key, 'Whole_Blood', 'GM12878_ATAC', 8, 400)}
SC = [('TICA ΔO (Δz × std)', 'mod'), ('RE std alone', 'std'), ('Δz alone', 'abs'), ('ChromBPNet |logFC|', 'cbp'), ('ChromBPNet peak strength', 'refc')]
CTRL = ['std', 'refc']


def auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float(AUC(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])) if len(a) >= 10 and len(b) >= 10 else np.nan


def make_bins(po, ne, x, k0, minpos, getp, getn):
    """po/ne: openness of positives/negatives. Returns list of (lo, hi) edges (hi exclusive except last)."""
    q = np.unique(np.quantile(po, np.linspace(0, 1, k0 + 1)))
    edges = list(q); edges[0] = -np.inf; edges[-1] = np.inf
    splits = 0
    while splits < 4:
        lo, hi = edges[-2], edges[-1]
        mp, mn = (po >= lo), (ne >= lo)
        dev = max(abs(auc(getp(c)[mp], getn(c)[mn]) - 0.5) for c in CTRL)
        sub = po[mp]
        if dev <= TOL or len(sub) < 2 * minpos: break
        med = float(np.median(sub))
        if med <= lo or (sub >= med).sum() < minpos or (sub < med).sum() < minpos: break
        edges = edges[:-1] + [med, np.inf]; splits += 1
    return edges, splits


rows, boots, binfo = [], [], {}
for name, (kp, kn, tis, m, k0, minpos) in SETS.items():
    def tab(keys):
        x = pd.DataFrame(index=pd.Index(keys.drop_duplicates().values, name='key')).join(T[tis], how='left')
        x = x.join(CB_[m].rename(columns={'abs_logfc': 'cbp', 'ref_logcounts': 'refc'}), how='left')
        x['obs'] = RE_OPEN[tis].reindex(re_of.reindex(x.index).values).values
        return x
    p, n = tab(kp), tab(kn)
    for var, vlab in (('obs', OBS_LAB[tis]), ('cbp_open', f'ChromBPNet predicted accessibility ({m})')):
        col = 'obs' if var == 'obs' else 'refc'
        pp, nn = p[p[col].notna()], n[n[col].notna()]
        po, ne = pp[col].values, nn[col].values
        edges, ns = make_bins(po, ne, None, k0, minpos, lambda c: pp[c].values.astype(float), lambda c: nn[c].values.astype(float))
        binfo[f'{name} | {var}'] = {'variable': vlab, 'edges': [float(e) for e in edges], 'top_splits': ns,
                                    'n_pos_used': int(len(pp)), 'n_neg_used': int(len(nn)), 'n_pos_dropped_no_openness': int(len(p) - len(pp))}
        pooled = {c: [0.0, 0.0] for _, c in SC}
        for b in range(len(edges) - 1):
            lo, hi = edges[b], edges[b + 1]
            mp, mn = (po >= lo) & (po < hi), (ne >= lo) & (ne < hi)
            r = {'benchmark': name, 'bin_var': var, 'bin_var_label': vlab, 'bin': b + 1, 'n_bins': len(edges) - 1, 'lo': lo, 'hi': hi,
                 'n_pos': int(mp.sum()), 'n_neg': int(mn.sum()), 'pos_frac': float(mp.sum() / max(mp.sum() + mn.sum(), 1)),
                 'is_top_split': b >= len(edges) - 2 - ns}
            for lab_, c in SC:
                a, z = pp[c].values[mp].astype(float), nn[c].values[mn].astype(float)
                a, z = a[np.isfinite(a)], z[np.isfinite(z)]
                v = auc(a, z); r[lab_] = v
                if np.isfinite(v):
                    w = len(a) * len(z); pooled[c][0] += v * w; pooled[c][1] += w
                    y = np.r_[np.ones(len(a)), np.zeros(len(z))]
                    bs = [AUC(y, np.r_[a[rng.integers(0, len(a), len(a))], z[rng.integers(0, len(z), len(z))]]) for _ in range(NREP)]
                    r[lab_ + ' lo'], r[lab_ + ' hi'] = np.percentile(bs, [2.5, 97.5])
            rows.append(r)
        r = {'benchmark': name, 'bin_var': var, 'bin_var_label': vlab, 'bin': 0, 'n_bins': len(edges) - 1, 'lo': np.nan, 'hi': np.nan,
             'n_pos': int(len(pp)), 'n_neg': int(len(nn)), 'is_top_split': False}
        for lab_, c in SC: r[lab_] = pooled[c][0] / pooled[c][1] if pooled[c][1] else np.nan   # within-bin pooled AUROC
        r['bin_label'] = 'within-bin pooled'; rows.append(r)
        r = dict(r); r['bin'] = -1; r['bin_label'] = 'unbinned'
        for lab_, c in SC: r[lab_] = auc(pp[c].values.astype(float), nn[c].values.astype(float))
        rows.append(r)
        print(name, var, 'bins', len(edges) - 1, 'top splits', ns, flush=True)
o = pd.DataFrame(rows); o.to_csv(f'{F}/results/g1_tissue_openness_bins.tsv', sep='\t', index=False)
json.dump(binfo, open(f'{F}/results/g1_bin_definitions.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(o[['benchmark', 'bin_var', 'bin', 'n_pos', 'n_neg'] + [s for s, _ in SC]].round(3).to_string(index=False))
