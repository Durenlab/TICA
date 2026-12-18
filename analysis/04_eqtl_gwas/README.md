# 4. eQTLs and GWAS fine-mapping

**Methods:** *Evaluating variant scores with GTEx eQTL label and
fine-mapping analyses*; *Evaluating variant scores with GWAS fine mapping.*

Whether variant scores prioritize fine-mapped eQTLs and trait-associated
variants, in the matching tissue.

## eQTL (GTEx v7 labels, GTEx v10 SuSiE fine-mapping, 48 tissues)

Run in order:

| File | What it does |
|---|---|
| `S01_full_eqtl_two_tissues.sh` | Per-tissue eQTL scoring, starting with two tissues as a check. |
| `S02_build_beta_matrix_48.sh` | Assembles the 48-tissue effect-size matrix. |
| `S03_fig5a_egene_enrichment.py` | eGene-lead and fine-mapped enrichment at top score cut-offs, per tissue. |
| `S04_fig5bcde_chain.sh` | Drives the rest of the eQTL chain. |
| `S05_fill_score_cache.py` | Fills the per-tissue score cache the chain reads. |

Fine-mapped sets come from Open Targets (release 26.09). AUROC uses a
MAF-matched background of 10 SNVs per labelled SNV from 50 MAF-quantile bins,
drawn from SNVs that are neither significant eQTLs nor in any credible set.

> Some filenames still carry old figure numbers (`fig5a`, `fig5bcde`). They
> are kept because the scripts call each other by name; the panel letters
> they refer to have since changed.

## GWAS

| File | What it does |
|---|---|
| `S01_select_and_fetch.py` | **The pre-specified disease screen**, and fetches the credible sets. |
| `N02_analysis.py` | Enrichment, dose–response and the ±200 kb local comparison. |
| `N04_qc.py` | QC on the fetched credible sets. |
| `C01v4_method_counts.py` | Counts credible sets per method, over all credible sets. |

The screen in `S01` was fixed **before any result was examined**: for each
disease on a predefined list whose relevant tissue had both a variant score
and an ENCODE ChromBPNet model, take the Open Targets study of the disease
itself — no proxy, family-history, medication or multi-trait phenotypes —
with SuSiE-inf fine-mapping, ≥ 50 credible sets, ≥ 50,000 participants and
≥ 5,000 cases, and the most credible sets. That ordering is the point: it is
what makes the disease results a test rather than a selection.

Credible sets larger than 50 variants are dropped, and each variant takes its
maximum PIP over the rest. Traits are scored in a relevant tissue: skeletal
muscle (height), whole blood (lymphocyte count), atrial appendage (atrial
fibrillation), pancreas (type 2 diabetes), prostate (prostate cancer).
