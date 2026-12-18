"""Fill Brain_Cortex and Adrenal_Gland in the |modified score| cache used by Section 5/6 (scores_maf1.npz),
using the new per-tissue modified scores (rescore_2tissues/per_tissue). All other columns, SNPs and MAFs unchanged.
Output: ${TICA_SCRATCH}/s6_rescore/scores_maf1_48tissues.npz (+ a small QC json in eqtl_section_48tissues/section6_finemap/results)."""
import json, numpy as np, pandas as pd
S6 = '${TICA_WORK}/Section6_new_finemap_test_1105'
z = np.load('${TICA_WORK}/Section5_GWAS/Fig6_revision_stats_1026/cache/scores_maf1.npz')
snp, maf, tissues, X = z['snp'], z['maf'], list(z['tissues'].astype(str)), z['X'].copy()
idx = pd.Series(np.arange(len(snp)), index=snp.astype(str))
qc = {}
for t in ('Brain_Cortex', 'Adrenal_Gland'):
    j = tissues.index(t); old = X[:, j].copy()
    m = pd.read_csv(f'{S6}/rescore_2tissues/per_tissue/{t}_modified_score.tsv', sep='\t', dtype={'SNP': str})
    m = m[m.SNP.isin(idx.index)]
    new = np.full(len(snp), np.nan, np.float32); new[idx[m.SNP].to_numpy()] = np.abs(m[t].to_numpy()).astype(np.float32)
    both = ~np.isnan(old) & ~np.isnan(new)
    qc[t] = dict(nan_before=float(np.isnan(old).mean()), nan_after=float(np.isnan(new).mean()), n_overlap_old=int(both.sum()),
                 frac_old_equal_new=float(np.mean(np.isclose(old[both], new[both], rtol=1e-5, atol=1e-7))) if both.any() else None,
                 spearman_old_new=float(pd.Series(old[both]).corr(pd.Series(new[both]), method='spearman')) if both.any() else None)
    X[:, j] = new
ref = tissues.index('Liver'); qc['Liver_nan_fraction_for_reference'] = float(np.isnan(X[:, ref]).mean())
np.savez('${TICA_SCRATCH}/s6_rescore/scores_maf1_48tissues.npz', snp=snp, maf=maf, tissues=z['tissues'], X=X,
         n_maf_all=z['n_maf_all'], n_score_rows=z['n_score_rows'])
json.dump(qc, open(f'{S6}/eqtl_section_48tissues/section6_finemap/results/score_cache_fill_qc.json', 'w'), indent=1)
print(json.dumps(qc, indent=1)); print('DONE')
