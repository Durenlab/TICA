# Toy example

A self-contained run of every stage of TICA, on data small enough for a
laptop. It needs no external dataset, no HOMER and no GPU.

```bash
cd example
bash run_pipeline.sh         # the real pipeline scripts, ~1 min
bash run_example.sh          # the same work via the library API, ~20 s
```

`run_pipeline.sh` runs `pipeline/01` through `pipeline/08` in order, exactly
as you would on ENCODE data. Only step 2 (HOMER motif scanning) is skipped,
because the toy data ships a motif-count matrix rather than sequences.

## The data

`data/` is **simulated**, not a subsample of ENCODE — no primary data are
redistributed here. It has the same structure as the real training matrices,
at 1/300 of the size:

| | real | toy |
|---|---|---|
| REs x samples | 11,229 x 42 | 400 x 12 |
| tissues | 23 | 6 |
| TFs | 190 | 20 |
| pair / triple features | 17,955 / 461,760 | 190 / 1,140 |
| variants | 9.4 M | 150 |

| File | Contents |
|---|---|
| `openness.bed` | RE coordinates + openness per sample (the ATAC matrix) |
| `expression.txt` | TF x sample TPM |
| `samples.txt` | sample ids, `<tissue>_rep<n>` |
| `tf_catalog.txt` | TFs with a motif annotation |
| `binding_counts.tsv` | RE x TF motif counts (stands in for the HOMER scan) |
| `variant_binding_delta.tsv` | per-variant motif-count change (library demo) |
| `variant_delta.bed` | the same, in the per-chromosome format `pipeline/06` and `08` read |
| `ground_truth_terms.tsv` | the 12 terms the accessibility was generated from |

Accessibility was generated from a sparse set of true single, pair and triple
effects plus noise, so there is a known answer to check the fit against.
`make_toy_data.py` rebuilds `data/` exactly (seed 20261217).

## What it runs

| Step | Module | Methods section |
|---|---|---|
| 1 | `tica.data` | Data sources and RE selection; Openness and expression |
| 2 | `tica.features` | Feature construction |
| 3 | `tica.train`, `tica.model` | Modeling tissue specific chromatin accessibility |
| 4 | `tica.evaluate` | Evaluation across tissues and REs |
| 5 | `tica.ablation` | TF ablation impacts and summary score |
| 6 | `tica.variant`, `tica.mapping` | Variant scoring; TF mapping score |

## Expected output

The run is seeded, so these numbers should reproduce:

```
TICA-P design matrix: 4,800 observations x 210 features
non-zero pair terms: 166 of 190
TICA-H design matrix: 4,800 observations x 1,348 features
planted terms recovered by TICA-H: 11/12 (753 non-zero of 1,348)

           pcc    rmse
TICA-H  0.8884  0.5807
TICA-P  0.8929  0.5880

assigned 150/150 variants to a single TF
```

`run_pipeline.sh` additionally reports leave-one-tissue-out accuracy
(overall mean per-RE PCC 0.8619) and scores 150 RE-variant rows down to 125
distinct variants.

Small differences in PyTorch or BLAS version can move the last digits; the
counts should not move.

> The per-tissue PCC figures in step 5 look poor, and that is a toy-data
> artifact: with 2 samples per tissue, a per-RE correlation across a held-out
> tissue is computed over 2 points and can only be +1 or -1. The overall
> number, across all 12 samples, is the meaningful one. On the real data each
> held-out tissue has many samples.

Outputs land in `output/`:

| File | Contents |
|---|---|
| `per_re_accuracy.tsv` | per-RE PCC and RMSE for both models |
| `ablation_scores.tsv` | S_i per TF, ranked |
| `ablation_signed_TF_by_tissue.tsv` | signed ablation impact per TF and tissue |
| `variant_scores.tsv` | dO per variant in one tissue context |
| `variant_tf_assignment.tsv` | the TF each variant was assigned to |

## What this is and is not

The toy run shows the **code path**, not the biology. Twelve tissues and 20
TFs cannot reproduce a result from the paper, and TICA-H does not beat TICA-P
at this size — with 1,348 features and 4,800 observations there is nothing
for the higher-order terms to buy. To reproduce published numbers, obtain the
real inputs (`docs/data_access.md`) and run `pipeline/`.
