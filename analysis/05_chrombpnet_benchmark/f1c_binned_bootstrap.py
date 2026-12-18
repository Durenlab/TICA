"""f1c: same bins/scores as f1, plus stratified bootstrap AUROC distributions (300 reps) per benchmark x bin x score for the violin plots.
f1: score decomposition (report.html section 9) within MAF bins and within RE-openness bins.
TICA score = predicted ΔO = Δz (abs_score) × RE std  (std undoes the z-scoring of accessibility).
Scores: TICA ΔO (modified_score) | RE std alone | Δz alone (abs_score) | ChromBPNet |logFC| | ChromBPNet peak strength (ref_logcounts).
Bins: MAF (0.01-0.05, 0.05-0.2, 0.2-0.5) and RE mean openness tertiles (mean raw openness across the 42 ATAC samples of the variant's RE,
RE = the one with max std, as in the methods). Same positives/negatives as chrombpnet_benchmark/scripts/08 (per-tissue Liver/Whole_Blood files).
Also: per-RE agreement of raw-scale std (used in scoring) with std of log2(x+1) openness (scale of the model's z-scoring)."""
import numpy as np, pandas as pd, glob, json
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import spearmanr, pearsonr
P = '${TICA_PALMETTO}'; CB = f'{P}/plot_0707_backup/chrombpnet_benchmark'; D, R = f'{CB}/data', f'{CB}/results'; F = f'{CB}/followup_1110'
OPEN = '${TICA_HOME}/openness/GTEx_region_500_openness.bed'
def load_t(path):
    L = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2, 3, 4, 5, 7, 9], names=['c', 's', 'e', 'r', 'a', 'abs', 'std', 'mod'], dtype={'c': str})
    L.index = L.c + ':' + L.s.astype(str) + ':' + L.e.astype(str) + ':' + L.r + ':' + L.a
    return L[['abs', 'std', 'mod']][~L.index.duplicated()]
T = {'Liver': load_t(f'{P}/more_caQTL/full_data/Liver_snp_signed_modified_score.bed'), 'Whole_Blood': load_t(f'{P}/ChromBPNET_QTL/data/Whole_Blood_snp_signed_modified_score.bed')}
def cbp(m):
    fs = glob.glob(f'{R}/chrombpnet_scores_{m}.tsv.gz') or sorted(glob.glob(f'{R}/chrombpnet_scores_{m}_chunk*.tsv.gz'))
    return pd.concat([pd.read_csv(f, sep='\t', usecols=['key', 'abs_logfc', 'ref_logcounts']) for f in fs]).set_index('key')
CB_ = {'liver_ATAC': cbp('liver_ATAC'), 'GM12878_ATAC': cbp('GM12878_ATAC')}
# RE per variant (max std) and RE openness (mean raw, plus std of raw and of log2(x+1))
dl = pd.read_csv(f'{CB}/sharper_features/data/_bench_delta.tsv.gz', sep='\t', header=None, usecols=[0, 1], names=['key', 're'])
rs = pd.read_csv(f'{P}/plot_0707_backup/snp_by_tissue_score/re_std.tsv', sep='\t'); rs.index = rs.re_chr + ':' + rs.re_start.astype(str) + ':' + rs.re_end.astype(str)
dl['std'] = rs['std'].reindex(dl.re).values
re_of = dl.sort_values('std', ascending=False).drop_duplicates('key').set_index('key').re
op = pd.read_csv(OPEN, sep='\t', header=None); op.index = op[0] + ':' + op[1].astype(str) + ':' + op[2].astype(str); X = op.iloc[:, 3:].values.astype(np.float64)
re_mean = pd.Series(X.mean(1), index=op.index); sd_raw = X.std(1, ddof=1); sd_log = np.log2(X + 1).std(1, ddof=1)
ok = (sd_raw > 0)
chk = None and {'n_REs': int(len(X)), 'spearman_std_raw_vs_std_log2': float(spearmanr(sd_raw[ok], sd_log[ok])[0]), 'pearson_std_raw_vs_std_log2': float(pearsonr(sd_raw[ok], sd_log[ok])[0]),
       'spearman_std_raw_vs_re_std_tsv': float(spearmanr(sd_raw[:200000], rs['std'].reindex(op.index[:200000]).values, nan_policy='omit')[0]),
       'spearman_std_log2_vs_mean_openness': float(spearmanr(sd_log[ok], X.mean(1)[ok])[0]), 'spearman_std_raw_vs_mean_openness': float(spearmanr(sd_raw[ok], X.mean(1)[ok])[0])}
del X, op
def auc(p, n):
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    return float(AUC(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])) if len(p) >= 10 and len(n) >= 10 else np.nan
lab = pd.read_csv(f'{D}/labels_liver_caqtl.tsv.gz', sep='\t'); us = pd.read_csv(f'{D}/universe_sample.tsv.gz', sep='\t'); tk = pd.read_csv(f'{D}/labels_tenk10k_pip05.tsv.gz', sep='\t')
eq = {t: pd.read_csv(f'{D}/labels_eqtl_{t}.tsv.gz', sep='\t') for t in ['liver', 'blood']}
SETS = {'Liver caQTL': (lab[lab.is_pos == 1][['key', 'maf']], lab[(lab.in_sample == 1) & (lab.is_pos == 0)][['key', 'maf']], 'Liver', 'liver_ATAC'),
        'TenK10K PBMC caQTL': (tk.rename(columns={'MAF': 'maf'})[['key', 'maf']], us[['key', 'maf']], 'Whole_Blood', 'GM12878_ATAC'),
        'Liver eQTL': (eq['liver'][(eq['liver'].set == 'CS') & (eq['liver'].pip >= 0.5)][['key', 'maf']], eq['liver'][eq['liver'].set == 'MAF_matched_bg'][['key', 'maf']], 'Liver', 'liver_ATAC'),
        'Blood eQTL': (eq['blood'][(eq['blood'].set == 'CS') & (eq['blood'].pip >= 0.5)][['key', 'maf']], eq['blood'][eq['blood'].set == 'MAF_matched_bg'][['key', 'maf']], 'Whole_Blood', 'GM12878_ATAC')}
SC = [('TICA ΔO (Δz × std)', 'mod'), ('RE std alone', 'std'), ('Δz alone', 'abs'), ('ChromBPNet |logFC|', 'cbp'), ('ChromBPNet peak strength', 'refc')]
CUTS = {}; MAFSRC = {'Liver caQTL': 'liver caQTL cohort MAF (caqtl_score_sorted_w_p_val.bed, maf column)', 'TenK10K PBMC caQTL': 'positives: TenK10K MAF; background: GTEx donor MAF', 'Liver eQTL': 'GTEx donor MAF (snpsets maf column)', 'Blood eQTL': 'GTEx donor MAF (snpsets maf column)'}
rows = []; NREP = 300; rng = np.random.default_rng(20261110)
for name, (Pd, Nd, tis, m) in SETS.items():
    def tab(d):
        x = d.set_index('key').join(T[tis], how='left').join(CB_[m].rename(columns={'abs_logfc': 'cbp', 'ref_logcounts': 'refc'}), how='left')
        x['open'] = re_mean.reindex(re_of.reindex(x.index).values).values; return x
    p, n = tab(Pd), tab(Nd)
    allo = np.r_[p.open.dropna(), n.open.dropna()]; oq = np.quantile(allo, [1 / 3, 2 / 3])
    CUTS[name] = {'openness_tertile_cutoffs': [float(oq[0]), float(oq[1])], 'openness_min_max': [float(allo.min()), float(allo.max())],
                  'n_pos_with_openness': int(p.open.notna().sum()), 'n_neg_with_openness': int(n.open.notna().sum()),
                  'maf_source': MAFSRC[name], 'maf_range_pos': [float(p.maf.min()), float(p.maf.max())]}
    bins = {'MAF 0.01–0.05': ('maf', 0.0, 0.05), 'MAF 0.05–0.2': ('maf', 0.05, 0.2), 'MAF 0.2–0.5': ('maf', 0.2, 0.51),
            'openness low': ('open', -np.inf, oq[0]), 'openness mid': ('open', oq[0], oq[1]), 'openness high': ('open', oq[1], np.inf), 'all': (None, None, None)}
    for bn, (col, lo, hi) in bins.items():
        if col is None: continue
        mp = ((p[col] >= lo) & (p[col] < hi)).values; mn = ((n[col] >= lo) & (n[col] < hi)).values
        for lab_, c in SC:
            a, b = p[c].values[mp].astype(float), n[c].values[mn].astype(float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < 10 or len(b) < 10: continue
            y = np.r_[np.ones(len(a)), np.zeros(len(b))]; sc = np.r_[a, b]
            rows.append({'benchmark': name, 'bin': bn, 'score': lab_, 'rep': -1, 'AUROC': float(AUC(y, sc)), 'n_pos': len(a), 'n_neg': len(b)})
            for r in range(NREP):
                ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
                rows.append({'benchmark': name, 'bin': bn, 'score': lab_, 'rep': r, 'AUROC': float(AUC(y, np.r_[a[ia], b[ib]])), 'n_pos': len(a), 'n_neg': len(b)})
    print(name, 'done', flush=True)
json.dump(CUTS, open(f'{F}/results/f1c_bin_definitions.json', 'w'), indent=1)
o = pd.DataFrame(rows); o.to_csv(f'{F}/results/f1c_binned_bootstrap.tsv.gz', sep='\t', index=False)
print(o[o.rep == -1].round(3).to_string(index=False))
