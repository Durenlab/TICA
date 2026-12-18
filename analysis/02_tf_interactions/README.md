# 2. TF interactions

**Methods:** *Evaluating learned TF interactions with ReMap ChIP seq
co-binding*; *Co-expression and pioneer labels among TF pairs*;
*Literature-based annotation of pioneer TFs.*

Whether the TF combinations the model keeps correspond to real ones.

## ChIP co-binding (ReMap 2022)

| File | What it does |
|---|---|
| `chip_outlier_lib.py` | Shared helpers: CRM background, contingency tables, odds ratios. |
| `00_remap_tf_biosamples.sh` | Biosample labels from the ReMap non-redundant peak set, for the cell-line-confined filter. |
| `00_download_jaspar_tfclass.py` | TF family annotation, for the same-family filter. |
| `01_audit_iqr_outliers.py` | Audits outlier pairs before filtering. |
| `02_family_filter_rerun.py` | The reported analysis, after excluding same-family and cell-line-confined pairs. |

Co-occurrence is a one-sided Fisher exact test over the CRM background, and
log(OR) is the pair's co-binding score. Two classes of pair are excluded
because ChIP overlap there need not mean co-binding: same DNA-binding-domain
family (494 pairs) and cell-line-confined pairs (578), 1,000 distinct pairs
in all, leaving 4,670.

## Pioneer-TF literature annotation

| File | What it does |
|---|---|
| `PIONEER_AGENT_README.md` | How the annotation agent works. |
| `pioneer_nonzero_0901.sh`, `pioneer_zero_0901.sh` | Run it over the 32 TFs with non-zero coefficients and the remaining 158. |

Publications come from Europe PMC; candidate passages need the TF symbol and
a chromatin-mechanism term in one sentence; `gpt-oss-120b` grades each 0–3.
A TF-level score of ≥ 2 for closed-chromatin access makes it a pioneer TF
(55 of 190).

> The endpoint needs an API key. It is read from the environment
> (`IU_LLM_API_KEY`), never from a file in this repository — do not commit a
> key. The graded passages and final labels are published as Supplementary
> Table S3/S3b, so the labels can be reused without re-running the model.
