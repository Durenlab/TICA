#!/usr/bin/env bash
# Run the real pipeline scripts, in order, on the toy dataset.
#
# This is the same chain you would run on ENCODE data, with two steps left
# out: step 2 (HOMER motif scanning), because the toy data ships a motif-count
# matrix instead of sequences, and the genome-wide Slurm array wrappers.
#
#   conda activate tica
#   cd example && bash run_pipeline.sh
#
# Takes about a minute. Use PYTHON=... to pick a different interpreter.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if command -v python >/dev/null 2>&1; then PYTHON=python
    elif command -v python3 >/dev/null 2>&1; then PYTHON=python3
    else echo "No python found; conda activate tica" >&2; exit 1; fi
fi

CFG=config.toy.yaml
P=../pipeline

step () { echo; echo "=================== $* ==================="; }

[ -f data/openness.bed ] || "$PYTHON" make_toy_data.py

step "1  build matrices"
"$PYTHON" $P/01_build_matrices.py --config $CFG

step "2  motif scanning   (SKIPPED: toy data ships binding_counts.tsv)"

step "3  features: TICA-P"
"$PYTHON" $P/03_build_features.py --config $CFG --model tica_p
step "4  train TICA-P"
"$PYTHON" $P/04_train_model.py --config $CFG --model tica_p

step "3  features: TICA-H  (triples from the pairs TICA-P kept)"
"$PYTHON" $P/03_build_features.py --config $CFG --model tica_h
step "4  train TICA-H"
"$PYTHON" $P/04_train_model.py --config $CFG --model tica_h

step "5  leave-one-tissue-out cross-validation"
"$PYTHON" $P/05_cv_leave_one_tissue_out.py --config $CFG --model tica_h

step "6  score variants (one tissue context)"
"$PYTHON" $P/06_score_variants.py --config $CFG \
    --delta data/variant_delta.bed --tissue Tissue1 \
    --out output/scores_Tissue1.tsv

step "7  TF ablation scores"
"$PYTHON" $P/07_ablation_scores.py --config $CFG --model tica_h

step "8  assign variants to TFs"
"$PYTHON" $P/08_map_variants_to_tf.py --config $CFG \
    --delta data/variant_delta.bed --out output/mapping.tsv

echo
echo "Done. Outputs in $(pwd)/output"
