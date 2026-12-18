# Analysis

One folder per section of the paper. Each holds the scripts that produce that
section's numbers — enrichments, tests, benchmarks and the tables behind them
— and its own README saying what to run, in what order, and which Methods
subsection it implements.

Plotting code is deliberately not included: these scripts write the tables
the figures were drawn from, not the figures themselves.

| Folder | Section | Methods subsections |
|---|---|---|
| `01_prediction_benchmark/` | Held-out tissues and REs; BIRD and Ropen baselines | Evaluation across tissues and REs |
| `02_tf_interactions/` | ReMap ChIP co-binding; TF co-expression; pioneer-TF annotation and enrichment | Evaluating learned TF interactions with ReMap ChIP seq co-binding; Co-expression and pioneer labels among TF pairs; Literature-based annotation of pioneer TFs |
| `03_caqtl/` | Liver caQTLs; TenK10K fine-mapped caQTLs | Evaluating variant scores with liver caQTLs; … with TenK10K fine mapped caQTLs |
| `04_eqtl_gwas/` | GTEx eQTL labels; fine-mapped eQTLs; GWAS fine-mapping | Evaluating variant scores with GTEx eQTL label and fine-mapping analyses; … with GWAS fine mapping |
| `05_chrombpnet_benchmark/` | TICA vs ChromBPNet across all four QTL sets | Benchmarking variant scores against ChromBPNet |
| `06_eqtl_tf_pairs/` | Cross-tissue eQTL analysis for mapped TFs | Cross-tissue eQTL analysis for mapped TFs |

All of these assume the pipeline has already been run: a trained model, the
genome-wide variant scores, the ablation scores and the variant-to-TF
assignment. See the top-level README.

## Paths

Unlike `tica/`, which takes everything from `config.yaml`, these scripts were
written against a cluster layout. The cluster-specific roots have been
replaced by environment variables:

```bash
cp paths.env.example paths.env
$EDITOR paths.env
source paths.env
```

`PROVENANCE.tsv` records, for every file here, which script in the working
tree it came from and how many paths were rewritten — so a result can be
traced back to the run that produced it.

## What was left out

These folders hold the scripts that compute the reported numbers. Report
builders, side-by-side diffs, per-attempt QC and superseded versions are not
included: each analysis appears once, in the form that produced the published
result. Where a script's name still carries an old figure number, it is kept
because other scripts call it by name.
