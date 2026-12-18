#!/bin/bash
# Per-TF x biosample peak counts from ReMap2022 non-redundant peaks (hg19),
# restricted to the 107 TFs with ChIP data. ~2.5 min.
# Usage: bash scripts/00_remap_tf_biosamples.sh > results/remap_tf_biosample_peakcounts.tsv
D=${TICA_PALMETTO}/0608_tri_retrain/data
awk -F'\t' 'NR==FNR{k[$1]=1;next}
  {split($4,a,":"); if(a[1] in k){n=split(a[2],b,","); for(i=1;i<=n;i++) c[a[1]"\t"b[i]]++}}
  END{for(x in c) print x"\t"c[x]}' \
  $D/tf_pair_stats/TF_nonzero.txt $D/remap2022_nr_macs2_hg19_v1_0.bed | sort
