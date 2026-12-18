#!/bin/bash

#SBATCH -J pioneer_nonzero
#SBATCH -p general
#SBATCH -t 7:00:00
#SBATCH --mem=8G
#SBATCH -A r01333

#SBATCH --array=0-3

#SBATCH -o ${TICA_WORK}/err_out/pioneer_nonzero_%A_%a.out
#SBATCH -e ${TICA_WORK}/err_out/pioneer_nonzero_%A_%a.err

#SBATCH --mail-type=all
#SBATCH --mail-user=YOUR_EMAIL@example.org


# ============================================================
# Environment
# ============================================================

module load conda/26.3.2

PROJECT=${TICA_WORK}/pioneer_tf_agent

cd "$PROJECT" || exit 1

source "$PROJECT/.venv/bin/activate"

source "$PROJECT/iu_llm_env.sh"

export OPENAI_API_KEY="$IU_LLM_API_KEY"
export OPENAI_BASE_URL="$IU_LLM_BASE_URL"


# ============================================================
# Input / output
# ============================================================

TF_LIST="$PROJECT/TF_w_non_zero_beta.txt"
OUTPUT_ROOT="$PROJECT/results_non_zero_beta_0901"

mkdir -p "$OUTPUT_ROOT"


# ============================================================
# Array configuration
# ============================================================

N_TASKS=4
TASK_ID="$SLURM_ARRAY_TASK_ID"

echo "============================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Array task:    $TASK_ID"
echo "Number tasks:  $N_TASKS"
echo "Host:          $(hostname)"
echo "Started:       $(date)"
echo "TF list:       $TF_LIST"
echo "============================================================"


# ============================================================
# Process TFs assigned to this array task
# ============================================================

LINE_NUMBER=0

while IFS= read -r TF || [[ -n "$TF" ]]; do

    # Remove Windows carriage return if present
    TF="${TF//$'\r'/}"

    # Skip empty lines
    [[ -z "$TF" ]] && continue

    # Skip comment lines
    [[ "$TF" == \#* ]] && continue

    # Assign this valid TF to one of the 4 array tasks
    ASSIGNED_TASK=$((LINE_NUMBER % N_TASKS))

    if [[ "$ASSIGNED_TASK" -eq "$TASK_ID" ]]; then

        echo
        echo "============================================================"
        echo "Starting TF: $TF"
        echo "Array task:  $TASK_ID"
        echo "Time:        $(date)"
        echo "============================================================"

        pioneer-tf "$TF" \
            --limit 100 \
            --model gpt-oss-120b \
            --output "$OUTPUT_ROOT"

        STATUS=$?

        if [[ "$STATUS" -eq 0 ]]; then
            echo "SUCCESS: $TF"
        else
            echo "FAILED: $TF (exit code $STATUS)"
        fi

        echo "Finished TF: $TF"
        echo "Time: $(date)"
    fi

    LINE_NUMBER=$((LINE_NUMBER + 1))

done < "$TF_LIST"


echo
echo "============================================================"
echo "Array task $TASK_ID finished"
echo "Time: $(date)"
echo "============================================================"