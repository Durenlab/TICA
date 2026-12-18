# 5. ChromBPNet benchmark

**Methods:** *Benchmarking variant scores against ChromBPNet.*

TICA against a sequence-to-function model on the same variants, across all
four QTL datasets.

| File | What it does |
|---|---|
| `f2_prepare_tissue_vars.py` | Assembles the per-tissue variant sets scored by both methods. |
| `f1_binned_decomposition.py` | Splits the score into its parts and bins by RE openness. |
| `f1c_binned_bootstrap.py` | Bootstrap confidence intervals for the binned comparison. |
| `f4_evaluate_tissues_heldout.py` | Evaluates across tissues, held out. |
| `g1_tissue_openness_bins.py` | Openness-matched bins, so the comparison is not driven by how open the element is. |
| `g2_metrics_and_48tissues.py` | Top-x% enrichment, AUROC and AUPR ratio across tissues. |
| `g7_metrics_with_ci.py` | The reported metrics with paired-bootstrap intervals. |

ChromBPNet scores a 2,114-bp hg19 window with each allele, as the absolute
log2 fold change in predicted total counts, averaged over both strands and
five folds. TICA uses the tissue-matched |ΔO|. Only SNVs scored by both are
used; indels are excluded for both.

Confidence intervals come from 300 paired bootstrap resamples with the same
indices for both methods (seed 20261111); a difference is called significant
only when the 95% interval of the difference excludes 0.

There is no whole-blood or PBMC ChromBPNet model, so the immune comparison
uses the mean of five ENCODE resting primary immune-cell models. No
model-quality filter was applied.
