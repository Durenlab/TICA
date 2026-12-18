#!/bin/bash
#SBATCH -J s6_fulleqtl2
#SBATCH -p general
#SBATCH -t 02:00:00
#SBATCH --mem=24G
#SBATCH -A r01333
#SBATCH -o ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S01_%j.out
#SBATCH -e ${TICA_WORK}/Section6_new_finemap_test_1105/eqtl_section_48tissues/logs/S01_%j.err
# Build full_eQTL_w_score_n_beta/{tissue}.bed for Brain_Cortex and Adrenal_Gland exactly as
# Palmetto_0824_backup/sh_file/process_full_eQTL_sh/scripts_eqtl_per_tissue/{tissue}.sh does:
#  GTEx v7 allpairs -> autosomes -> per variant keep the gene with the smallest nominal p (pval, slope, slope_se, maf)
#  -> inner join with the tissue's SNP score file (chr start end ref alt abs_score sign std signed_score modified_score signed_modified_score).
# The score file is rebuilt from the new per-tissue outputs (rescore_2tissues/per_tissue): signed_score and modified_score
# (= |score| x RE std, best RE per SNP); std = modified/|score|. Then links the 46 existing tissue files + these 2 into one folder.
set -euo pipefail
export LC_ALL=C
S6=${TICA_WORK}/Section6_new_finemap_test_1105
PT=$S6/rescore_2tissues/per_tissue
E=$S6/eqtl_section_48tissues
OUT=$E/full_eQTL_w_score_n_beta_48
GT=$(find ${TICA_SCRATCH}/s6_rescore/gtex_v7 -type d -name GTEx_Analysis_v7_eQTL_all_associations | head -1)
TMP=${TICA_SCRATCH}/s6_rescore/full_eqtl_tmp; mkdir -p $TMP
for tissue in Brain_Cortex Adrenal_Gland; do
  echo "[$(date)] $tissue"
  score_file=$TMP/${tissue}_snp_signed_modified_score.bed
  # SNP key chr:start:end:ref:alt ; score.tsv has signed_score, modified_score.tsv has modified_score (both sorted by SNP)
  join -t $'\t' <(tail -n +2 $PT/${tissue}_score.tsv | sort -t $'\t' -k1,1) <(tail -n +2 $PT/${tissue}_modified_score.tsv | sort -t $'\t' -k1,1) |
    awk -F'\t' -v OFS='\t' '{split($1,a,":"); s=$2+0; m=$3+0; ab=(s<0?-s:s); sg=(s<0?"-":"+");
         std=(ab>0? m/ab : "NA"); print a[1],a[2],a[3],a[4],a[5],ab,sg,std,s,m,(s<0?-m:m)}' > $score_file
  echo "score rows: $(wc -l < $score_file)"
  tmp_eqtl=$TMP/${tissue}_tmp_eqtl.bed
  zcat $GT/${tissue}.allpairs.txt.gz | awk -v FS='[[:space:]]+' -v OFS='\t' '
  NR==1 { for (i=1;i<=NF;i++) { if ($i=="variant_id") vid=i; if ($i=="maf") maf=i; if ($i=="pval_nominal") p=i; if ($i=="slope") beta=i; if ($i=="slope_se") se=i }
          if (!vid || !maf || !p || !beta || !se) { print "ERROR: Missing required columns in header" > "/dev/stderr"; exit 1 }; next }
  { split($(vid), a, "_"); chr=a[1]; pos=a[2]+0; ref=a[3]; alt=a[4]
    if (chr !~ /^(1[0-9]|2[0-2]|[1-9])$/) next
    key=chr OFS pos OFS ref OFS alt; pval=$(p)+0
    if (!(key in best_p) || pval < best_p[key]) { best_p[key]=pval; best_beta[key]=$(beta)+0; best_se[key]=$(se)+0; best_maf[key]=$(maf)+0 } }
  END { for (k in best_p) { split(k,a,OFS); print a[1],a[2]-1,a[2],a[3],a[4],best_p[k],best_beta[k],best_se[k],best_maf[k] } }' > $tmp_eqtl
  echo "eQTL variants: $(wc -l < $tmp_eqtl)"
  awk -v FS='\t' -v OFS='\t' '
  NR==FNR { key=$1 OFS $2 OFS $3 OFS $4 OFS $5; abs_score[key]=$6; sign[key]=$7; std[key]=$8; signed[key]=$9; mod[key]=$10; smod[key]=$11; next }
  BEGIN { print "chr","start","end","ref","alt","pval","beta","beta_se","maf","abs_score","sign","std","signed_score","modified_score","signed_modified_score" }
  { key=$1 OFS $2 OFS $3 OFS $4 OFS $5
    if (key in abs_score) print $1,$2,$3,$4,$5,$6,$7,$8,$9,abs_score[key],sign[key],std[key],signed[key],mod[key],smod[key] }' $score_file $tmp_eqtl > $OUT/${tissue}.bed
  echo "[$(date)] $tissue full_eQTL rows: $(($(wc -l < $OUT/${tissue}.bed)-1))"
done
for f in ${TICA_PALMETTO}_0824_backup/full_eQTL_w_score_n_beta/*.bed; do ln -sfn $f $OUT/; done
echo "tissue files: $(ls $OUT/*.bed | wc -l)"
echo DONE
