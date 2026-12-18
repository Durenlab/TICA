# 3. caQTLs

**Methods:** *Evaluating variant scores with liver caQTLs*; *… with TenK10K
fine mapped caQTLs.*

Do variant scores rank real caQTLs highly, in two independent datasets?

| File | What it does |
|---|---|
| `caqtl_1kb_fold_enrichment_table.ipynb` | Fold enrichment of liver caQTL lead variants among top-ranked scores, by MAF. |
| `caQTL_enrichment_and_MAF_contrast_stats.ipynb` | The MAF/score contrast across caQTL-strength quartiles, with bootstrap confidence intervals. |
| `g10_caqtl_metrics_major.py` | TenK10K: average precision over random, per cell type and pooled, with permutation significance. |

**Liver** uses the Currin et al. ±1 kb analysis (35,361 caPeaks), because
TICA predicts a variant's effect on the RE containing it and those lead
variants lie within 1 kb of their peak. After hg38→hg19 conversion and
matching, 1,590,507 scored variants have caQTL statistics; 17,164 are lead
variants of significant caPeaks.

**TenK10K** uses only the six major cell types (≥ 5% of nuclei), because
fine-mapping power varies widely and rare cell types contribute few,
poorly resolved caQTLs. Whole blood is the primary score.

> The two liver notebooks are the original analysis and carry some plotting
> alongside the statistics. The main liver notebook (`0817.ipynb`), which is
> mostly figure code, is deliberately not included.
