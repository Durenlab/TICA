#!/bin/bash
#SBATCH --job-name=tica_score
#SBATCH --array=1-22
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/score_%A_%a.out
#SBATCH --error=logs/score_%A_%a.err
#
# Step 6: score every variant on one chromosome, in one tissue context.
# Set --account and --partition from config.yaml, or pass them on the
# command line. Genome-wide scoring must not run on a login node.
#
#   sbatch pipeline/slurm/score_variants.sbatch Liver

set -euo pipefail
TISSUE="${1:?usage: sbatch score_variants.sbatch <tissue>}"
CHR="chr${SLURM_ARRAY_TASK_ID}"

mkdir -p logs
source activate tica

python pipeline/06_score_variants.py \
    --config config.yaml \
    --tissue "$TISSUE" \
    --chrom "$CHR"
