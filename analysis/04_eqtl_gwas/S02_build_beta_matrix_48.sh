#!/bin/bash

#SBATCH -J s6_beta48
#SBATCH -p general
#SBATCH -t 02:00:00
#SBATCH --mem=48G
#SBATCH -A r01333

#SBATCH -o ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S02_beta48_%j.out
#SBATCH -e ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S02_beta48_%j.err



# ============================================================
# Load conda environment
# ============================================================
module load conda/26.3.2
unset PYTHONPATH
conda activate hui_openness_bigred

set -euo pipefail


# ============================================================
# Paths
# ============================================================
INPUT_DIR="${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/full_eQTL_w_score_n_beta_48"

TARGET_DIR="${TICA_SCRATCH}/s6_rescore/beta_matrix_48"

SCRIPT_DIR="${TARGET_DIR}/scripts"
INTERMEDIATE_DIR="${TARGET_DIR}/intermediate"
COL_DIR="${INTERMEDIATE_DIR}/aligned_columns"
SORT_TMP="${INTERMEDIATE_DIR}/sort_tmp"
FINAL_DIR="${TARGET_DIR}/final"
LOG_DIR="${TARGET_DIR}/logs"

TISSUE_LIST="${INTERMEDIATE_DIR}/tissue_list.txt"
SNP_KEYS_RAW="${INTERMEDIATE_DIR}/snp_keys_raw.tsv"
SNP_DICT="${INTERMEDIATE_DIR}/snp_dict.tsv"

RUN_LOG="${LOG_DIR}/map_full_eQTL_run.log"


# ============================================================
# Create output directories
# ============================================================
mkdir -p \
    "${SCRIPT_DIR}" \
    "${INTERMEDIATE_DIR}" \
    "${COL_DIR}" \
    "${SORT_TMP}" \
    "${FINAL_DIR}" \
    "${LOG_DIR}"


# ============================================================
# Keep a copy of this submitted shell script
# ============================================================
if [[ -f "$0" ]]; then
    current_script=$(readlink -f "$0")
    target_script="${SCRIPT_DIR}/$(basename "$0")"

    if [[ "${current_script}" != "${target_script}" ]]; then
        cp -f "$0" "${target_script}"
    fi
fi


# ============================================================
# Persistent workflow log
# ============================================================
exec > >(tee -a "${RUN_LOG}") 2>&1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}


log "============================================================"
log "Starting / resuming full eQTL beta / SE / z mapping"
log "Input directory : ${INPUT_DIR}"
log "Target directory: ${TARGET_DIR}"
log "SLURM job ID    : ${SLURM_JOB_ID:-NA}"
log "============================================================"


# ============================================================
# Sanity checks
# ============================================================
if [[ ! -d "${INPUT_DIR}" ]]; then
    log "ERROR: input directory does not exist:"
    log "${INPUT_DIR}"
    exit 1
fi


shopt -s nullglob
BED_FILES=("${INPUT_DIR}"/*.bed)
shopt -u nullglob

if (( ${#BED_FILES[@]} == 0 )); then
    log "ERROR: no .bed files found in ${INPUT_DIR}"
    exit 1
fi

log "Found ${#BED_FILES[@]} tissue BED files"


# ============================================================
# Step 1
# Tissue list
#
# Restart-safe:
# reuse existing file if present and non-empty.
# ============================================================
log "------------------------------------------------------------"
log "Step 1: tissue list"

if [[ -s "${TISSUE_LIST}" ]]; then

    log "Existing tissue list found; reusing:"
    log "${TISSUE_LIST}"

else

    log "Creating tissue list"

    printf '%s\n' "${BED_FILES[@]##*/}" \
        | sed 's/\.bed$//' \
        | LC_ALL=C sort \
        > "${TISSUE_LIST}"

fi


N_TISSUES=$(wc -l < "${TISSUE_LIST}")

log "Number of tissues: ${N_TISSUES}"


# ============================================================
# Step 2A
# Raw SNP key extraction
#
# Restart-safe:
# reuse existing file if present.
# ============================================================
log "------------------------------------------------------------"
log "Step 2A: raw SNP key extraction"

if [[ -s "${SNP_KEYS_RAW}" ]]; then

    log "Existing SNP key file found; reusing:"
    log "${SNP_KEYS_RAW}"

else

    log "Extracting chr/start/end/ref/alt from all tissue BED files"

    awk '
        BEGIN {
            OFS="\t"
        }

        NF >= 8 {
            print $1, $2, $3, $4, $5
        }
    ' "${BED_FILES[@]}" > "${SNP_KEYS_RAW}"

fi


RAW_N=$(wc -l < "${SNP_KEYS_RAW}")
log "Total SNP rows before deduplication: ${RAW_N}"


# ============================================================
# Step 2B
# Union SNP dictionary
#
# Restart-safe:
# reuse existing dictionary if present.
# ============================================================
log "------------------------------------------------------------"
log "Step 2B: union SNP dictionary"

if [[ -s "${SNP_DICT}" ]]; then

    log "Existing SNP dictionary found; reusing:"
    log "${SNP_DICT}"

else

    log "Sorting and deduplicating SNP keys"

    LC_ALL=C sort \
        -T "${SORT_TMP}" \
        --buffer-size=24G \
        -u \
        -k1,1V \
        -k2,2n \
        -k3,3n \
        -k4,4 \
        -k5,5 \
        "${SNP_KEYS_RAW}" \
        > "${SNP_DICT}"

fi


N_SNPS=$(wc -l < "${SNP_DICT}")
log "Final unique SNP count: ${N_SNPS}"


# ============================================================
# Step 3
# Align each tissue to union SNP dictionary
#
# Restart-safe:
# if beta/se/z outputs all exist and have N_SNPS rows,
# that tissue is skipped.
#
# Missing SNP:
#     beta = NA
#     SE   = NA
#     z    = NA
#
# Invalid / zero / negative / malformed SE:
#     beta preserved
#     SE preserved
#     z = NA
#
# No significance filtering.
# ============================================================
log "------------------------------------------------------------"
log "Step 3: aligning tissue files to union SNP dictionary"


while IFS= read -r tissue; do

    bed="${INPUT_DIR}/${tissue}.bed"

    beta_out="${COL_DIR}/${tissue}.beta.tsv"
    se_out="${COL_DIR}/${tissue}.se.tsv"
    z_out="${COL_DIR}/${tissue}.z.tsv"

    beta_tmp="${beta_out}.tmp"
    se_tmp="${se_out}.tmp"
    z_tmp="${z_out}.tmp"


    # --------------------------------------------------------
    # Skip already completed tissues
    # --------------------------------------------------------
    if [[ -s "${beta_out}" && \
          -s "${se_out}" && \
          -s "${z_out}" ]]; then

        beta_n=$(wc -l < "${beta_out}")
        se_n=$(wc -l < "${se_out}")
        z_n=$(wc -l < "${z_out}")

        if [[ ${beta_n} -eq ${N_SNPS} && \
              ${se_n} -eq ${N_SNPS} && \
              ${z_n} -eq ${N_SNPS} ]]; then

            log "Skipping ${tissue}: aligned outputs already complete"
            continue
        fi
    fi


    # --------------------------------------------------------
    # Remove stale temp files from a previous failed attempt
    # --------------------------------------------------------
    rm -f "${beta_tmp}" "${se_tmp}" "${z_tmp}"


    # --------------------------------------------------------
    # Entire missing / empty tissue file
    # --------------------------------------------------------
    if [[ ! -s "${bed}" ]]; then

        log "WARNING: missing or empty tissue BED:"
        log "${bed}"
        log "Writing NA for all ${N_SNPS} SNPs"

        awk -v n="${N_SNPS}" '
            BEGIN {
                for (i=1; i<=n; i++)
                    print "NA"
            }
        ' > "${beta_tmp}"

        cp "${beta_tmp}" "${se_tmp}"
        cp "${beta_tmp}" "${z_tmp}"

        mv "${beta_tmp}" "${beta_out}"
        mv "${se_tmp}" "${se_out}"
        mv "${z_tmp}" "${z_out}"

        continue
    fi


    log "Processing ${tissue}"


    # --------------------------------------------------------
    # First file:
    #   SNP_DICT
    #
    # Second file:
    #   tissue BED
    #
    # BED columns:
    #   1-5 = chr/start/end/ref/alt
    #   6   = p-value
    #   7   = beta
    #   8   = beta_se
    # --------------------------------------------------------
    awk \
        -v beta_out="${beta_tmp}" \
        -v se_out="${se_tmp}" \
        -v z_out="${z_tmp}" \
        -v tissue="${tissue}" \
        '
        BEGIN {
            OFS="\t"
        }


        # ----------------------------------------------------
        # First file: master SNP dictionary
        # ----------------------------------------------------
        NR == FNR {

            key=$1 OFS $2 OFS $3 OFS $4 OFS $5

            wanted[key]=1
            order[++n]=key

            next
        }


        # ----------------------------------------------------
        # Second file: tissue BED
        # ----------------------------------------------------
        NF >= 8 {

            key=$1 OFS $2 OFS $3 OFS $4 OFS $5

            if (key in wanted) {

                beta[key]=$7
                se[key]=$8
            }
        }


        # ----------------------------------------------------
        # Emit aligned values
        # ----------------------------------------------------
        END {

            invalid_se=0
            missing_snp=0


            for (i=1; i<=n; i++) {

                key=order[i]


                # --------------------------------------------
                # SNP found in this tissue
                # --------------------------------------------
                if (key in beta) {

                    b=beta[key]
                    s=se[key]


                    # Always preserve original beta and SE
                    print b > beta_out
                    print s > se_out


                    # ----------------------------------------
                    # Validate SE before beta / SE
                    #
                    # Accept examples such as:
                    #   0.12
                    #   1
                    #   1e-05
                    #   1E-05
                    #   +1.2e-03
                    #
                    # Reject:
                    #   empty
                    #   NA
                    #   .
                    #   malformed strings
                    # ----------------------------------------
                    if (s == "" || \
                        s == "NA" || \
                        s == "." || \
                        s !~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) {

                        print "NA" > z_out
                        invalid_se++

                    }
                    else {

                        s_num = s + 0


                        # ------------------------------------
                        # Zero / negative / underflowed SE:
                        # preserve beta + SE but z = NA
                        # ------------------------------------
                        if (s_num <= 0) {

                            print "NA" > z_out
                            invalid_se++

                        }
                        else {

                            b_num = b + 0
                            print b_num / s_num > z_out
                        }
                    }

                }


                # --------------------------------------------
                # SNP absent from tissue
                # --------------------------------------------
                else {

                    print "NA" > beta_out
                    print "NA" > se_out
                    print "NA" > z_out

                    missing_snp++
                }
            }


            close(beta_out)
            close(se_out)
            close(z_out)


            # -----------------------------------------------
            # Report tissue-level QC to stderr / Slurm log
            # -----------------------------------------------
            print "QC_TISSUE\t" tissue \
                  "\tMISSING_SNPS\t" missing_snp \
                  "\tINVALID_SE\t" invalid_se \
                  > "/dev/stderr"
        }
        ' \
        "${SNP_DICT}" \
        "${bed}"


    # --------------------------------------------------------
    # Only promote temporary outputs after successful awk
    # --------------------------------------------------------
    mv "${beta_tmp}" "${beta_out}"
    mv "${se_tmp}" "${se_out}"
    mv "${z_tmp}" "${z_out}"


    # --------------------------------------------------------
    # Validate aligned row counts
    # --------------------------------------------------------
    beta_n=$(wc -l < "${beta_out}")
    se_n=$(wc -l < "${se_out}")
    z_n=$(wc -l < "${z_out}")


    if [[ ${beta_n} -ne ${N_SNPS} || \
          ${se_n} -ne ${N_SNPS} || \
          ${z_n} -ne ${N_SNPS} ]]; then

        log "ERROR: row-count mismatch for ${tissue}"
        log "beta rows = ${beta_n}"
        log "SE rows   = ${se_n}"
        log "z rows    = ${z_n}"
        log "expected  = ${N_SNPS}"

        exit 1
    fi


    log "Finished ${tissue}"

done < "${TISSUE_LIST}"


# ============================================================
# Step 4
# Assemble final matrices
# ============================================================
log "------------------------------------------------------------"
log "Step 4: assembling final matrices"


mapfile -t TISSUES < "${TISSUE_LIST}"


BETA_COLS=()
SE_COLS=()
Z_COLS=()


for tissue in "${TISSUES[@]}"; do

    BETA_COLS+=("${COL_DIR}/${tissue}.beta.tsv")
    SE_COLS+=("${COL_DIR}/${tissue}.se.tsv")
    Z_COLS+=("${COL_DIR}/${tissue}.z.tsv")

done


# ============================================================
# Header
# ============================================================
HEADER="${INTERMEDIATE_DIR}/matrix_header.tsv"

{
    printf 'chr\tstart\tend\tref\talt'

    for tissue in "${TISSUES[@]}"; do
        printf '\t%s' "${tissue}"
    done

    printf '\n'

} > "${HEADER}"


# ============================================================
# Final filenames
# ============================================================
BETA_FINAL="${FINAL_DIR}/eQTL_beta_full.tsv"
SE_FINAL="${FINAL_DIR}/eQTL_beta_se_full.tsv"
Z_FINAL="${FINAL_DIR}/eQTL_z_full.tsv"


# ============================================================
# Beta matrix
# ============================================================
log "Building beta matrix"

{
    cat "${HEADER}"
    paste "${SNP_DICT}" "${BETA_COLS[@]}"
} > "${BETA_FINAL}.tmp"

mv "${BETA_FINAL}.tmp" "${BETA_FINAL}"


# ============================================================
# SE matrix
# ============================================================
log "Building beta SE matrix"

{
    cat "${HEADER}"
    paste "${SNP_DICT}" "${SE_COLS[@]}"
} > "${SE_FINAL}.tmp"

mv "${SE_FINAL}.tmp" "${SE_FINAL}"


# ============================================================
# Z-score matrix
# ============================================================
log "Building beta/SE z-score matrix"

{
    cat "${HEADER}"
    paste "${SNP_DICT}" "${Z_COLS[@]}"
} > "${Z_FINAL}.tmp"

mv "${Z_FINAL}.tmp" "${Z_FINAL}"


# ============================================================
# No-header versions
# ============================================================
tail -n +2 "${BETA_FINAL}" \
    > "${FINAL_DIR}/eQTL_beta_full_noheader.tsv"

tail -n +2 "${SE_FINAL}" \
    > "${FINAL_DIR}/eQTL_beta_se_full_noheader.tsv"

tail -n +2 "${Z_FINAL}" \
    > "${FINAL_DIR}/eQTL_z_full_noheader.tsv"


# ============================================================
# Step 5
# Validate final products
# ============================================================
log "------------------------------------------------------------"
log "Step 5: validating final products"


EXPECTED_ROWS=$((N_SNPS + 1))


for f in \
    "${BETA_FINAL}" \
    "${SE_FINAL}" \
    "${Z_FINAL}"
do

    n=$(wc -l < "${f}")

    if [[ ${n} -ne ${EXPECTED_ROWS} ]]; then

        log "ERROR: ${f}"
        log "Observed rows: ${n}"
        log "Expected rows: ${EXPECTED_ROWS}"

        exit 1
    fi


    log "Final file:"
    log "${f}"
    log "Rows: ${n}"
    log "Size: $(du -h "${f}" | cut -f1)"

done


# ============================================================
# Step 6
# Missing-value summary
# ============================================================
log "------------------------------------------------------------"
log "Step 6: calculating missing-value summary"


awk '
    BEGIN {
        FS="\t"
    }

    NR > 1 {

        for (i=6; i<=NF; i++) {

            total++

            if ($i == "NA")
                missing++
        }
    }

    END {

        printf "number_of_snps\t%d\n", NR-1
        printf "number_of_tissues\t%d\n", NF-5
        printf "total_snp_tissue_cells\t%d\n", total
        printf "missing_NA_cells\t%d\n", missing

        if (total > 0)
            printf "missing_fraction\t%.8f\n", missing/total
    }
' "${BETA_FINAL}" \
    > "${FINAL_DIR}/mapping_summary.tsv"


log "Mapping summary:"
cat "${FINAL_DIR}/mapping_summary.tsv"


# ============================================================
# Disk usage summary
# ============================================================
{
    echo -e "directory\tsize"
    echo -e "intermediate\t$(du -sh "${INTERMEDIATE_DIR}" | cut -f1)"
    echo -e "final\t$(du -sh "${FINAL_DIR}" | cut -f1)"
} > "${FINAL_DIR}/disk_usage_summary.tsv"


log "============================================================"
log "Completed successfully"
log "============================================================"