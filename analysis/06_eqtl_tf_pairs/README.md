# 6. Cross-tissue eQTL analysis for mapped TFs

**Methods:** *Cross-tissue eQTL analysis for mapped TFs.*

If a variant acts through a given TF, its eQTL effect should track that TF's
expression across tissues.

Run in order:

| File | What it does |
|---|---|
| `common.py` | Shared loading and the per-pair correlation. |
| `S00_prep_reproduce.py` | Reproduces the base result before any variation. |
| `S01_tissue_covariates.py` | Tissue-level covariates. |
| `S02_delta_mapped.py` | Binding changes for mapped variants. |
| `S03a_onek1k_pseudobulk.py`, `S03b_tenk10k_extract.py`, `S03c_tenk10k_test.py` | Independent single-cell replication. |
| `T1_power_adjusted.py` | Power-adjusted version. |
| `T2_competitor.py` | Against a competing assignment. |
| `T4_heldout_tissues.py` | Held-out tissues. |
| `T5_remap_by_class.py` | Re-mapping by TF class. |

Applied to the 639,236 significant GTEx v7 eQTL variants. For each mapped
TF–variant pair, the Spearman correlation between the TF's log2 expression
and the variant's eQTL effect size across the 23 tissues with matched
expression. TFs with more than 10 mapped variants are evaluated; each TF's
P-value distribution is summarized by a one-sided KS statistic and compared
with 1,000 equally sized random sets of eligible variants not mapped to that
TF, Benjamini–Hochberg adjusted across TFs.

> A per-pair cross-tissue test needs at least 5 tissues with an effect size;
> pairs below that produce P = 0 artifacts and must not be reported.

Needs the variant-to-TF assignment (`pipeline/08`).
