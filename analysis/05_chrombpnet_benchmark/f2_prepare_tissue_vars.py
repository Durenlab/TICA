"""f2: per-tissue variant lists for ChromBPNet scoring: GTEx v10 SuSiE PIP>=0.5 SNVs + MAF-matched background (exact manuscript sets)
+ a fixed 50k subset of the 200k universe sample (for the top-1% cut-off). SNVs in the TICA-scored universe only."""
import pandas as pd, numpy as np
B = '${TICA_WORK}'; CB = f'{B}/chrombpnet_benchmark'; F = f'{CB}/followup_1110'
SS = f'{B}/Section6_new_finemap_test_1105/eqtl_report/results'
us = pd.read_csv(f'{CB}/data/universe_sample.tsv.gz', sep='\t').iloc[:50000]; us.key.to_frame().to_csv(f'{F}/data/universe_50k_keys.tsv.gz', sep='\t', index=False)
for t in ['lung', 'thyroid', 'spleen', 'stomach', 'adrenal_gland', 'colon_transverse', 'colon_sigmoid', 'muscle', 'heart_left_ventricle', 'nerve_tibial', 'pancreas', 'artery_tibial']:
    d = pd.read_csv(f'{SS}/snpsets_gtex-v10_ge_{t}.tsv.gz', sep='\t')
    p = d[(d.set == 'CS') & (d.pip >= 0.5)].model_variant_key; bg = d[d.set == 'MAF_matched_bg'].model_variant_key
    k = pd.concat([us.key, p, bg]).drop_duplicates()
    v = k.str.split(':', expand=True); v.columns = ['chr', 'start0', 'end', 'ref', 'alt']; v.insert(0, 'key', k.values)
    v = v[(v.ref.str.len() == 1) & (v.alt.str.len() == 1)]
    v.to_csv(f'{F}/data/vars_{t}.tsv.gz', sep='\t', index=False); print(t, 'pip>=0.5', len(p), 'bg', len(bg), 'to score (SNV)', len(v))
