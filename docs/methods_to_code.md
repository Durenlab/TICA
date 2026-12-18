# Methods → code

Each Methods subsection of the paper, and the file that implements it.

`tica/` is the reusable method and takes every path from `config.yaml`.
`pipeline/` runs it end to end. `analysis/` holds the scripts that produced
the reported numbers; they read their roots from `analysis/paths.env`
(see `analysis/paths.env.example`), and `analysis/PROVENANCE.tsv` records
where each came from.

## The model

| Methods subsection | Code |
|---|---|
| Data sources and RE selection | `tica/data.py` · `pipeline/01_build_matrices.py` |
| Openness and expression | `tica/data.py` (`load_training_data`) |
| TF binding through motif scanning | `pipeline/02_scan_motifs.py` (HOMER `findMotifs.pl -find`) |
| Feature construction | `tica/features.py` · `pipeline/03_build_features.py` |
| Modeling tissue specific chromatin accessibility | `tica/model.py`, `tica/train.py` · `pipeline/04_train_model.py` |
| Evaluation across tissues and REs | `tica/evaluate.py`, `tica/train.leave_one_tissue_out` · `pipeline/05_cv_leave_one_tissue_out.py` · `analysis/01_prediction_benchmark/` |

## Derived scores

| Methods subsection | Code |
|---|---|
| TF ablation impacts and summary score | `tica/ablation.py` · `pipeline/07_ablation_scores.py` |
| Variant scoring through sequence perturbation | `tica/variant.py` · `pipeline/06_score_variants.py` |
| TF mapping score and variant-to-TF assignment | `tica/mapping.py` · `pipeline/08_map_variants_to_tf.py` |

## Evaluations

| Methods subsection | Code |
|---|---|
| Evaluating learned TF interactions with ReMap ChIP seq co-binding | `analysis/02_tf_interactions/01_audit_iqr_outliers.py`, `02_family_filter_rerun.py`, `chip_outlier_lib.py` |
| Co-expression and pioneer labels among TF pairs | `analysis/02_tf_interactions/` |
| Literature-based annotation of pioneer TFs | `analysis/02_tf_interactions/pioneer_*.sh`, `README.md` |
| Evaluating variant scores with liver caQTLs | `analysis/03_caqtl/` |
| Evaluating variant scores with TenK10K fine mapped caQTLs | `analysis/03_caqtl/g10_caqtl_metrics_major.py` |
| Evaluating variant scores with GTEx eQTL label and fine-mapping analyses | `analysis/04_eqtl_gwas/S01_full_eqtl_two_tissues.sh` … `S05_fill_score_cache.py` |
| Evaluating variant scores with GWAS fine mapping | `analysis/04_eqtl_gwas/S01_select_and_fetch.py` (the pre-specified disease screen), `N02_analysis.py`, `N04_qc.py` |
| Benchmarking variant scores against ChromBPNet | `analysis/05_chrombpnet_benchmark/` |
| Cross-tissue eQTL analysis for mapped TFs | `analysis/06_eqtl_tf_pairs/` |

## Notes that matter for reproduction

- **The ablation score is the v2 definition.** Single-TF terms are scored on
  the z scale, like pair and triple terms, because all three were stacked and
  standardized together during training. An earlier version used raw log2
  expression for single terms. Single terms are only ~0.6% of the TICA-H
  score, so little moves, but v2 is what the paper reports.
- **S_i sums the absolute per-tissue impacts.** `pipeline/07` writes both the
  signed and the absolute TF × tissue table; `pipeline/08` reads the
  absolute one. Summing the signed table lets tissues cancel and silently
  leaves variants unassigned.
- **Only the summed ablation score is used.** `tica.mapping.ablation_weights`
  also accepts a single tissue, but no result in the paper uses it.
- **RMSE is reported on the log2 scale** throughout, matching the scale the
  model is fitted on (`analysis/01_prediction_benchmark/L01_rmse_log2.py`).
- **Everything is hg19.** TenK10K and GTEx v10 fine-mapping are distributed
  in GRCh38 and are lifted over inside the analysis scripts.
- **Plotting code is not included** (see `analysis/README.md`); these scripts
  write the tables the figures were drawn from.
