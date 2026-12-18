#!/bin/bash
#SBATCH -p general
#SBATCH -t 04:00:00
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH -A r01333
#SBATCH -o ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S04_%x_%j.out
#SBATCH -e ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S04_%x_%j.err
# Fig 5b-e + Supp chain inside a Section 6 mirror of 1029_figure_revision/ablation_mapping and 1102_figure_revision.
# usage: sbatch -J NAME --export=ALL,MIRROR=<mirror root>,BETA_PATH=<eQTL_beta_full.tsv>[,ONLY_TRI=1] S04_fig5bcde_chain.sh
# Same commands/env as the originals (04b_fig5_variant.sh, 05a_fig5_muscle_mapping.sh, run_py.sh, 03_pair_level_stats.sh, 05, 04_method_bars).
set -eo pipefail
module load conda/26.3.2
unset PYTHONPATH
conda activate hui_openness_bigred
export BETA_PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
AM=$MIRROR/1029_figure_revision/ablation_mapping; F2=$MIRROR/1102_figure_revision
echo "MIRROR=$MIRROR BETA_PATH=$BETA_PATH"; head -1 $BETA_PATH | tr '\t' '\n' | tail -n +2 | wc -l | xargs echo "beta tissue columns:"
cd $AM
run04() { MAPPING=tables/snp_tf_mapping_ablation_v2.tsv.gz MAP_VERSION=$1 RULE=base XVAR=$2 SNP_SET=old0924 python -u scripts/04_fig5_rerun.py > logs/04_$1_$2.log 2>&1; echo "04 $1 $2 exit $?"; }
run04 tri_sum expr &
if [ -z "$ONLY_TRI" ]; then
  run04 tri_sum impact &
  run04 pair_sum expr &
  run04 pair_sum impact &
  ( cd $F2 && MAPPING=${TICA_WORK}/1029_figure_revision/ablation_mapping/tables/snp_tf_mapping_ablation.tsv.gz \
    MAP_VERSION=muscle SNP_SET=old0924 XVAR=expr RULE=base python -u scripts/05a_fig5_muscle_mapping.py > logs/05a_muscle.log 2>&1; echo "05a exit $?" ) &
fi
wait
ls -d $AM/fig5_* 
[ -n "$ONLY_TRI" ] && { echo DONE_TRI_ONLY; exit 0; }
cd $AM && python -u scripts/14_fig5_spearman.py && python -u scripts/17_fig5b_black_labels.py
cd $F2 && python -u scripts/03_pair_level_stats.py
module load python/3.13.5 2>/dev/null || true
cd $F2 && PYTHONPATH=scripts/pylib python -u scripts/05_fig5_examples_and_tables.py && PYTHONPATH=scripts/pylib python -u scripts/04_fig5_method_bars.py
echo DONE
