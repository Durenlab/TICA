# Data access

No primary data are redistributed in this repository. Every dataset below is
public or available through its own access process. Paths are set in
`config.yaml` (see `config.example.yaml`).

All TICA coordinates are **hg19**. Datasets released in GRCh38 are lifted over
with CrossMap or the UCSC chain file, as noted.

## Training data

| Data | Source | Notes |
|---|---|---|
| ATAC-seq (42 samples, 23 tissues) | ENCODE | Accessions in Supplementary Table S1. Used for RE definition and openness. |
| RNA-seq (same 42 samples) | ENCODE | TPM; gives the TF expression matrix. |
| TF motifs | Nonredundant PWM collection compiled by PECA (ENCODE, HT-SELEX, JASPAR, HOMER) | Ships with `resources/`; see `resources/README.md`. |

## Evaluation data

| Data | Source | Access |
|---|---|---|
| GTEx v7 WGS genotypes (635 donors) | dbGaP `phs000424.v7.p1`, genotype-calls package `phg000830.v1` | **Controlled access** — apply through dbGaP. |
| GTEx v7 eQTL (eGenes, significant pairs) | GTEx portal | Public. |
| GTEx v10 fine-mapped eQTL (SuSiE, 48 tissues) | Open Targets Platform, release 26.09 | Public. |
| GWAS fine-mapping (SuSiE-inf credible sets) | Open Targets Platform, release 26.09 | Public. Study accessions: height `GCST90692713`, lymphocyte count `GCST90692928`, atrial fibrillation `GCST90624412`, type 2 diabetes `GCST90475667`, prostate cancer `GCST90475185`. |
| Liver caQTL | Currin et al. 2021, *Am J Hum Genet* | Public supplementary data: nominal summary statistics and the ±1 kb significant caPeak list. |
| TenK10K fine-mapped caQTL | Xue et al., TenK10K data repository | Public. GRCh38 → hg19 liftover required. |
| ReMap 2022 CRM catalog (hg19) | ReMap | Public. |
| Human TF catalog (DNA-binding-domain families) | Lambert et al. 2018, *Cell* | Public. |
| ENCODE ChromBPNet models (`chrombpnet_nobias`, 5 folds) | ENCODE | Public. Accessions in Supplementary Table S16. |
| Literature for pioneer-TF annotation | Europe PMC REST API | Public. |

## External tools

- **HOMER** ≥ 4.11 with the hg19 genome package, for `findMotifs.pl -find`.
- **bedtools** ≥ 2.30.
- **CrossMap** and the UCSC `hg38ToHg19` chain file, for liftover.
- **BIRD** and **Ropen**, only to reproduce the baseline comparisons
  (`analysis/01_prediction_benchmark/`).

## A note on the language model used for pioneer annotation

The pioneer-TF literature annotation (`analysis/02_tf_interactions/pioneer_annotation/`)
calls `gpt-oss-120b` through the Indiana University REALLM endpoint. The endpoint
URL and API key are read from the environment (`REALLM_API_KEY`), never from a
file in this repository. The retrieved passages, the prompts, the per-paper
scores and the final TF-level labels are all published as Supplementary
Table S3/S3b, so the annotation can be inspected and reused without re-running
the model.
