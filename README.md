# TICA

**TF Interaction-based Chromatin Accessibility** — a model of chromatin
accessibility that learns how a regulatory element changes between cellular
contexts, and uses it to score noncoding variants and name the transcription
factor each variant acts through.

<!-- TODO: add docs/images/Fig1_overview.png (manuscript Figure 1) -->

## Overview

Sequence-to-function models are fitted on the *between-region* axis: why one
piece of genome is accessible and another is not. TICA is fitted on the other
axis — how accessibility at **one** element changes **between contexts**. Each
element's accessibility is standardized across samples before fitting, so the
model has to explain context, not location.

Two inputs describe a regulatory element in a context:

- **binding potential** — motif occurrences in the element's sequence;
- **context** — the expression of each TF in that sample.

Features are formed for single TFs, TF **pairs** and TF **triples**, so the
model can represent combinatorial regulation. Two models are released:

| Model | Features | Use |
|---|---|---|
| **TICA-P** | 190 single + 17,955 pair terms | pairwise interactions, interpretable coefficients |
| **TICA-H** | the above + 461,760 triple terms | higher-order interactions; used for all variant scores |

From a trained model TICA derives three quantities used throughout the paper:

- **ΔO**, a variant score: the predicted change in openness when an allele is
  substituted into the element and the sequence is rescanned, in a chosen
  tissue context.
- **S_i**, a TF ablation score: how much the prediction moves when TF *i*'s
  expression is set to zero *in silico*, summed over every term containing it.
- **s_iv**, a TF mapping score: `|Δ motif count| × S_i`, which assigns a
  variant to the TF it most plausibly acts through.

## Requirements

| | |
|---|---|
| Python | 3.9 (the published models were trained with 3.9.12) |
| PyTorch | 1.13.x — a GPU is recommended for TICA-H but not required |
| scikit-learn | 1.2.1 (used for the elastic-net α search) |
| HOMER | ≥ 4.11 with the **hg19** genome package, for motif scanning |
| bedtools | ≥ 2.30 |
| CrossMap / UCSC liftOver | only for datasets released in GRCh38 |

See [docs/installation.md](docs/installation.md) for details, and
[docs/data_access.md](docs/data_access.md) for every input dataset and how to
obtain it.

## Installation

```bash
git clone https://github.com/Durenlab/TICA.git
cd TICA
conda env create -f environment.yml
conda activate tica
```

Install PyTorch to match your CUDA version (replace the pinned CPU wheel in
`environment.yml`); see <https://pytorch.org>.

Install HOMER separately — it is not available through conda:

```bash
perl configureHomer.pl -install hg19
```

Then copy the configuration template and edit the paths:

```bash
cp config.example.yaml config.yaml
```

## Quick start

Run the bundled toy example end to end (a few minutes, CPU only, no external
data needed):

```bash
cd example
bash run_example.sh
```

It trains a small TICA-P and TICA-H on the toy matrices in `example/data/`,
scores a handful of variants, and writes ablation and mapping scores to
`example/output/`. `example/README.md` lists the expected numbers.

On real data the pipeline runs as numbered steps:

```bash
python pipeline/01_build_matrices.py   --config config.yaml
python pipeline/02_scan_motifs.py      --config config.yaml
python pipeline/03_build_features.py   --config config.yaml
python pipeline/04_train_model.py      --config config.yaml --model tica_p
python pipeline/04_train_model.py      --config config.yaml --model tica_h
python pipeline/05_cv_leave_one_tissue_out.py --config config.yaml --model tica_h
python pipeline/06_score_variants.py   --config config.yaml --tissue Liver
python pipeline/07_ablation_scores.py  --config config.yaml --model tica_h
python pipeline/08_map_variants_to_tf.py --config config.yaml
```

Steps 6 and 8 are genome-wide and are meant to run as Slurm array jobs;
templates are in `pipeline/slurm/`.

To watch the whole chain run before you have the real data:

```bash
cd example && bash run_pipeline.sh     # about a minute
```

## Repository layout

```
tica/        importable library: the model and the three derived scores
pipeline/    numbered end-to-end steps, each driven by config.yaml
analysis/    one folder per manuscript section, each with its own README
example/     toy dataset and a runnable end-to-end demo
docs/        installation, data access, tutorial, Methods-to-code map
resources/   motif collection, motif-to-TF table, TSS annotation
```

`analysis/` follows the paper:

| Folder | Manuscript |
|---|---|
| `01_prediction_benchmark/` | held-out tissues and REs; BIRD and Ropen baselines |
| `02_tf_interactions/` | ReMap ChIP co-binding, TF co-expression, pioneer-TF annotation and enrichment |
| `03_caqtl/` | liver caQTLs and TenK10K fine-mapped caQTLs |
| `04_eqtl_gwas/` | GTEx eQTL labels, fine-mapped eQTLs, GWAS fine-mapping |
| `05_chrombpnet_benchmark/` | TICA vs ChromBPNet on all four QTL sets |
| `06_eqtl_tf_pairs/` | cross-tissue eQTL analysis for mapped TFs |

[docs/methods_to_code.md](docs/methods_to_code.md) maps every Methods
subsection of the paper to the file that implements it.

## Documentation

- [docs/installation.md](docs/installation.md)
- [docs/data_access.md](docs/data_access.md) — every dataset, with accessions
- [docs/tutorial.md](docs/tutorial.md) — the toy example, step by step
- [docs/methods_to_code.md](docs/methods_to_code.md) — Methods → code
- API: docstrings in `tica/`

## Citation

```bibtex
@article{tica2026,
  title   = {Modelling chromatin accessibility from sequence and transcription
             factor expression explains context-dependent effects of
             noncoding variants},
  author  = {Ma, Hui and Duren, Zhana},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

<!-- TODO: replace with journal, volume and DOI on publication -->

## Authors

Hui Ma and Zhana Duren, Department of Medical and Molecular Genetics and
Center for Computational Biology and Bioinformatics, Indiana University School
of Medicine.

## License

MIT — see [LICENSE](LICENSE).
