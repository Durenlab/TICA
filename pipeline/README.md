# Pipeline

The end-to-end steps, in order. Every script takes `--config config.yaml`;
no data path is hard-coded.

| Step | Script | Methods subsection | Scale |
|---|---|---|---|
| 1 | `01_build_matrices.py` | Data sources and RE selection; Openness and expression | minutes |
| 2 | `02_scan_motifs.py` | TF binding through motif scanning | hours (HOMER) |
| 3 | `03_build_features.py` | Feature construction | minutes |
| 4 | `04_train_model.py` | Modeling tissue specific chromatin accessibility | TICA-P minutes; TICA-H hours, GPU recommended |
| 5 | `05_cv_leave_one_tissue_out.py` | Evaluation across tissues and REs | 23 folds |
| 6 | `06_score_variants.py` | Variant scoring through sequence perturbation | genome-wide, Slurm array |
| 7 | `07_ablation_scores.py` | TF ablation impacts and summary score | minutes |
| 8 | `08_map_variants_to_tf.py` | TF mapping score and variant-to-TF assignment | genome-wide, Slurm array |

Order matters in two places:

- **step 4 is run twice.** `--model tica_p` first; TICA-H's triples are built
  from the pairs TICA-P kept, so `--model tica_h` reads its coefficients.
- **step 8 needs step 7.** It weights the mapping score by S_i, reading the
  *absolute* impact table step 7 writes.

## On a cluster

Steps 6 and 8 run per chromosome and should not run on a login node.
Templates are in `slurm/`; set `compute.slurm_account` and
`compute.slurm_partition` in `config.yaml`.

```bash
sbatch pipeline/slurm/score_variants.sbatch
sbatch pipeline/slurm/map_variants.sbatch
```

## Trying it without the real data

`example/run_pipeline.sh` runs this whole chain on a simulated dataset in
about a minute, with no HOMER and no GPU. Only step 2 is skipped: the toy
data ships a motif-count matrix instead of sequences.

```bash
cd example && bash run_pipeline.sh
```

`run_example.sh` does the same work through the library API instead of the
command line, if you would rather read it as Python.
