# Installation

## 1. Clone and create the environment

```bash
git clone https://github.com/Durenlab/TICA.git
cd TICA
conda env create -f environment.yml
conda activate tica
```

The environment pins the versions the published models were trained with:
Python 3.9.12, PyTorch 1.13.x, scikit-learn 1.2.1.

## 2. PyTorch

`environment.yml` installs the CPU wheel so the environment resolves anywhere.
TICA-P trains on CPU in minutes; TICA-H has 479,905 features and is much faster
on a GPU. To use one, install the build matching your CUDA version, for example:

```bash
pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cu117
```

Check:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. HOMER

HOMER is not installable through conda and must be set up separately
(<http://homer.ucsd.edu/homer/>). TICA uses `findMotifs.pl` in FASTA mode
(`-find`) and needs the **hg19** genome package:

```bash
perl configureHomer.pl -install hg19
```

Put the HOMER `bin` directory in `config.yaml` under `genome.homer_bin`, or on
your `PATH`.

## 4. Configure paths

```bash
cp config.example.yaml config.yaml
```

Edit the paths. No path is hard-coded in the code: every script takes
`--config`. See [data_access.md](data_access.md) for what each input is and
where to get it.

## 5. Verify

```bash
python -c "import tica; print(tica.__version__)"
cd example && bash run_example.sh
```

The toy run finishes in a few minutes on a laptop and needs none of the
external datasets. `example/README.md` lists the numbers it should print.

## Running on a cluster

`pipeline/slurm/` holds sbatch templates for the two genome-wide steps
(variant scoring and variant-to-TF mapping), which are array jobs over tissues
and chromosomes. Set `compute.slurm_account` and `compute.slurm_partition` in
`config.yaml`.

## Troubleshooting

**`findMotifs.pl: command not found`** — HOMER is not on `PATH`; set
`genome.homer_bin` in `config.yaml`.

**Out of memory in step 3 or 4** — TICA-H's feature matrix is built in blocks
of REs. Lower `model.tica_h.batch_res` in `config.yaml`.

**Coordinates do not match** — TICA is hg19 throughout. TenK10K and GTEx v10
fine-mapping are distributed in GRCh38 and are lifted over by the analysis
scripts; check that CrossMap and the chain file are installed.
