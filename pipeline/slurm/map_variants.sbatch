#!/bin/bash
#SBATCH --job-name=tica_map
#SBATCH --array=1-22
#SBATCH --time=4:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/map_%A_%a.out
#SBATCH --error=logs/map_%A_%a.err
#
# Step 8: assign variants to TFs, one chromosome per array task.
# Needs step 7 (the ablation table) to have run.
#
#   sbatch pipeline/slurm/map_variants.sbatch

set -euo pipefail
CHR="chr${SLURM_ARRAY_TASK_ID}"

mkdir -p logs results/mapping
source activate tica

python pipeline/08_map_variants_to_tf.py \
    --config config.yaml \
    --delta "results/variant_scores/delta_${CHR}.bed" \
    --out   "results/mapping/mapping_${CHR}.tsv"
