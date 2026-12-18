"""N02 (1209 copy of gwas_newtraits_1208/scripts/N02_analysis.py; only the folder changed) (2026-12-08): Fig 6-style fine-mapped GWAS tests for new tissue-matched traits (liver, thyroid, lung, colon, artery), with the
unchanged Section 6 core (gwas_report/scripts/fm_core.py; same filters as G01: SuSiE-inf, credible sets <= 50 variants, rsID -> unique
model key, scored SNPs with donor MAF >= 1%, SNP PIP = max over credible sets). Per trait in its matched tissue: Mann-Whitney AUROC,
top 1/5/10% Fisher OR (Fig 6a), score percentile by PIP bin (Fig 6b), +-200 kb local background (Fig 6c). Tissue specificity: AUROC
of PIP>=0.5 vs the same MAF-matched background in every tissue, and the matched tissue's rank. Writes gwas_newtraits_1208/results/."""
import sys
sys.path.insert(0, '${TICA_WORK}/Section6_new_finemap_test_1105/gwas_report/scripts')
import numpy as np, pandas as pd
from scipy import stats
import fm_core as fc
N = '${TICA_WORK}/Section6_new_finemap_test_1105/gwas_newtraits_1209_v2'; OUT = f'{N}/results'
import os
if os.path.exists(f'{OUT}/dataset_summary.tsv'): sys.exit('results exist')
T = pd.read_csv(f'{N}/scripts/traits.tsv', sep='\t'); MAXCS = 50; rng = np.random.default_rng(20261208)
raw = {}
for r in T.itertuples():
    d = pd.read_csv(f'{N}/data/{r.study}_cs.tsv', sep='\t', dtype=str)
    d['pip'] = d.pip.astype(float); d['locus_size'] = d.locus_size.astype(int); d['rsid'] = d.rsids.fillna('').str.split(';').str[0]
    raw[r.study] = d
S = fc.Scores(); print('scores', S.X.shape, flush=True)
missing = [t for t in T.tissue if t not in S.tissues]; assert not missing, missing
mpu, status = fc.rsid_map(pd.concat(raw.values()).rsid); r2k = dict(zip(mpu.rsid, mpu.model_variant_key)); inuni = set(S.snp)
flow, summ, mwr, enr, loc, pipbin, spec = [], [], [], [], [], [], []
for r in T.itertuples():
    d0 = raw[r.study]
    d = d0[(d0.finemapping_method == 'SuSiE-inf') & (d0.locus_size <= MAXCS)]
    rec = d.assign(key=d.rsid.map(r2k)); rec = rec[rec.key.isin(inuni)]
    s, m, e, sets, l = fc.analyze(S, rng, r.study, r.label, r.tissue, rec)
    for x in (s, l): x.update(group=r.group)
    flow.append({'study_id': r.study, 'label': r.label, 'credible sets (all methods)': d0.credible_set_id.nunique(),
                 'SuSiE-inf sets': d0[d0.finemapping_method == 'SuSiE-inf'].credible_set_id.nunique(), 'SuSiE-inf sets <=50 variants': d.credible_set_id.nunique(),
                 'unique variants': d.variant_id_GRCh38.nunique(), 'scored SNPs': s['n_scored_snps'], 'scored SNPs PIP>=0.5': s['n_pip_ge05'],
                 'scored SNPs PIP>=0.95': s['n_pip_ge095'], 'credible sets with a scored SNP': rec.credible_set_id.nunique()})
    summ.append(s); loc.append(l)
    for x in m: x.update(label=r.label, group=r.group, tissue=r.tissue)
    for x in e: x.update(label=r.label, group=r.group, tissue=r.tissue)
    mwr += m; enr += e
    sets.to_csv(f'{OUT}/snpsets_{r.study}.tsv.gz', sep='\t', index=False)
    # Fig 6b: mean matched-tissue percentile by PIP bin (MAF-matched background + CS bins)
    cs, bg = sets[sets.set == 'CS'], sets[sets.set == 'MAF_matched_bg']
    for name, sel in [('Background', bg), ('PIP < 0.1', cs[cs.pip < 0.1]), ('0.1-0.5', cs[(cs.pip >= 0.1) & (cs.pip < 0.5)]), ('PIP >= 0.5', cs[cs.pip >= 0.5])]:
        v = sel.pct_matched.to_numpy()
        pipbin.append(dict(study_id=r.study, label=r.label, group=r.group, bin=name, n=len(v), mean_pct=float(v.mean()) if len(v) else np.nan,
                           se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan))
    # tissue specificity: AUROC in every tissue for the same positives / background
    ii = S.idx[cs[cs.pip >= 0.5].model_variant_key].to_numpy(); bb = S.idx[bg.model_variant_key].to_numpy()
    au = {t: fc.mw(S.X[ii, j], S.X[bb, j])['auc'] for j, t in enumerate(S.tissues)}
    a = pd.Series(au).sort_values(ascending=False)
    for t, v in a.items(): spec.append(dict(study_id=r.study, label=r.label, group=r.group, tissue=t, auroc=v, matched=t == r.tissue, rank=int(a.index.get_loc(t)) + 1, n_tissues=len(a)))
    print(r.study, r.label, r.tissue, {k: s[k] for k in ['n_scored_snps', 'n_pip_ge05', 'n_pip_ge095']}, 'matched rank', int(a.index.get_loc(r.tissue)) + 1, flush=True)
pd.DataFrame(flow).to_csv(f'{OUT}/qc_flow.tsv', sep='\t', index=False); pd.DataFrame(mwr).to_csv(f'{OUT}/mannwhitney.tsv', sep='\t', index=False)
pd.DataFrame(enr).to_csv(f'{OUT}/top_pct_enrichment.tsv', sep='\t', index=False); pd.DataFrame(loc).to_csv(f'{OUT}/local_background.tsv', sep='\t', index=False)
pd.DataFrame(pipbin).to_csv(f'{OUT}/pip_bins.tsv', sep='\t', index=False); pd.DataFrame(spec).to_csv(f'{OUT}/tissue_specificity_auroc.tsv', sep='\t', index=False)
pd.DataFrame(summ).to_csv(f'{OUT}/dataset_summary.tsv', sep='\t', index=False); print('done')
