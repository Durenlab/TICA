"""N04 (1209 copy of gwas_newtraits_1208/scripts/N04_qc.py; only the folder and candidate table changed) (2026-12-08): per-GWAS data-quality analysis for the new traits, same QC as the current Fig 6 analysis (gwas_report/scripts/G01):
retention flow (steps 1-11), reasons variants were lost, retention by PIP bin, per-credible-set coverage (PIP mass carried by scored
SNPs; is the top-PIP variant scored), credible-set size, plus GWAS metadata (N, cases, publication, fine-mapping method/confidence from
the Open Targets candidate table) and a sensitivity rerun of the main tests on well-covered credible sets (>= 80% of PIP scored).
Writes results/qc_*.tsv and results/qc_sensitivity_cov80.tsv."""
import sys, os
sys.path.insert(0, '${TICA_WORK}/Section6_new_finemap_test_1105/gwas_report/scripts')
import numpy as np, pandas as pd
import fm_core as fc
N = '${TICA_WORK}/Section6_new_finemap_test_1105/gwas_newtraits_1209_v2'; OUT = f'{N}/results'
if os.path.exists(f'{OUT}/qc_flow_full.tsv'): sys.exit('QC exists')
T = pd.read_csv(f'{N}/scripts/traits.tsv', sep='\t'); MAXCS = 50; rng = np.random.default_rng(20261208)
cand = pd.read_csv(f'{N}/results/C01_ot_candidate_studies_v4.tsv', sep='\t').drop_duplicates('study').set_index('study')
raw = {}
for r in T.itertuples():
    d = pd.read_csv(f'{N}/data/{r.study}_cs.tsv', sep='\t', dtype=str)
    d['pip'] = d.pip.astype(float); d['locus_size'] = d.locus_size.astype(int); d['rsid'] = d.rsids.fillna('').str.split(';').str[0]; raw[r.study] = d
S = fc.Scores(); mpu, status = fc.rsid_map(pd.concat(raw.values()).rsid); r2k = dict(zip(mpu.rsid, mpu.model_variant_key)); inuni = set(S.snp)
flow, unm, pipret, cscov, meta, sens = [], [], [], [], [], []
for r in T.itertuples():
    d0 = raw[r.study]; d = d0[(d0.finemapping_method == 'SuSiE-inf') & (d0.locus_size <= MAXCS)]
    v = d.drop_duplicates('variant_id_GRCh38').copy(); al = v.variant_id_GRCh38.str.split('_', expand=True)
    v['snv'] = (al[2].str.len() == 1) & (al[3].str.len() == 1); v['has_rs'] = v.rsid != ''; v['mapped'] = v.rsid.isin(r2k); v['in_uni'] = v.rsid.map(r2k).isin(inuni)
    v['pip_max'] = v.variant_id_GRCh38.map(d.groupby('variant_id_GRCh38').pip.max())
    rec = d.assign(key=d.rsid.map(r2k)); rec = rec[rec.key.isin(inuni)]; per = rec.groupby('key').pip.max()
    flow.append({'study_id': r.study, 'label': r.label, '1 credible sets, all methods': d0.credible_set_id.nunique(),
                 '2 SuSiE-inf credible sets': d0[d0.finemapping_method == 'SuSiE-inf'].credible_set_id.nunique(),
                 '3 any-method sets with <=50 variants': d0[d0.locus_size <= MAXCS].credible_set_id.nunique(), '4 SuSiE-inf sets with <=50 variants (analysed)': d.credible_set_id.nunique(),
                 '5 variant x credible-set records': len(d), '6 unique variants': len(v), '6a of which SNVs': int(v.snv.sum()), '7 unique variants with an rsID': int(v.has_rs.sum()),
                 '8 rsID maps uniquely to a model variant': int(v.mapped.sum()), '9 in scored universe (donor MAF>=1%)': int(v.in_uni.sum()),
                 '10 unique scored SNPs (after max-PIP collapse)': len(per), '11 credible sets with >=1 scored SNP': rec.credible_set_id.nunique(),
                 'scored SNPs PIP>=0.5': int((per >= 0.5).sum()), 'scored SNPs PIP>=0.95': int((per >= 0.95).sum()), 'scored SNPs PIP<0.1': int((per < 0.1).sum())})
    rs_status = v.rsid.map(status)
    reason = np.select([~v.has_rs, ~v.snv & ~v.mapped, rs_status.isna(), ~v.mapped, ~v.in_uni], ['no rsID', 'indel, not in model', 'rsID not in model/donor variant set',
                        'rsID maps to >1 model variant', 'model variant MAF<1% or not scored'], 'scored')
    unm.append(pd.Series(reason).value_counts().rename(r.study))
    for name, lo_, hi_ in [('<0.1', 0, 0.1), ('0.1-0.5', 0.1, 0.5), ('0.5-0.95', 0.5, 0.95), ('>=0.95', 0.95, 1.01)]:
        q = v[(v.pip_max >= lo_) & (v.pip_max < hi_)]
        pipret.append(dict(study_id=r.study, label=r.label, pip_bin=name, n_variants=len(q), n_scored=int(q.in_uni.sum()), frac_scored=q.in_uni.mean() if len(q) else np.nan))
    lead = d.sort_values('pip', ascending=False).drop_duplicates('credible_set_id').set_index('credible_set_id')
    sc = d.assign(sc=d.rsid.map(r2k).isin(inuni))
    cov = sc.groupby('credible_set_id').agg(size=('pip', 'size'), pip_total=('pip', 'sum'))
    cov['pip_scored'] = sc[sc.sc].groupby('credible_set_id').pip.sum(); cov['pip_scored'] = cov.pip_scored.fillna(0)
    cov['lead_pip'] = lead.pip; cov['lead_scored'] = lead.rsid.map(r2k).isin(inuni); cov.insert(0, 'study_id', r.study); cscov.append(cov.reset_index())
    c = cand.loc[r.study] if r.study in cand.index else None
    meta.append(dict(study_id=r.study, label=r.label, tissue=r.tissue, n_samples=None if c is None else c.n_samples, n_cases=None if c is None else c.n_cases,
                     author=None if c is None else c.author, date=None if c is None else c.date, project=None if c is None else c.project,
                     finemapping=', '.join(sorted(d0.finemapping_method.dropna().unique())), confidence=', '.join(sorted(d0.confidence.dropna().unique()))[:200],
                     median_cs_size=float(cov['size'].median()), frac_single_variant_cs=float((cov['size'] == 1).mean()),
                     frac_cs_lead_scored=float(cov.lead_scored.mean()), median_frac_pip_scored=float((cov.pip_scored / cov.pip_total).median()),
                     frac_cs_ge80pct_pip_scored=float((cov.pip_scored >= 0.8 * cov.pip_total).mean())))
    good = set(cov.index[cov.pip_scored >= 0.8 * cov.pip_total]); rg = rec[rec.credible_set_id.isin(good)]
    if (rg.groupby('key').pip.max() >= 0.5).sum() >= 10:
        s, m, e, _, l = fc.analyze(S, rng, r.study + '_cov80', r.label, r.tissue, rg)
        mm = {x['contrast']: x for x in m}
        sens.append(dict(study_id=r.study, label=r.label, n_pip_ge05=s['n_pip_ge05'], auc_bg=mm['PIP>=0.5 vs MAF-matched non-CS']['auc'], p_bg=mm['PIP>=0.5 vs MAF-matched non-CS']['p'],
                         auc_within=mm['PIP>=0.5 vs PIP<0.1 (within CS)']['auc'], p_within=mm['PIP>=0.5 vs PIP<0.1 (within CS)']['p'], local=l['mean_local_pct'], p_local=l['p_wilcoxon']))
    else: sens.append(dict(study_id=r.study, label=r.label, n_pip_ge05=int((rg.groupby('key').pip.max() >= 0.5).sum())))
    print(r.study, meta[-1], flush=True)
pd.DataFrame(flow).to_csv(f'{OUT}/qc_flow_full.tsv', sep='\t', index=False); pd.concat(unm, axis=1).fillna(0).astype(int).to_csv(f'{OUT}/qc_variant_loss_reasons.tsv', sep='\t')
pd.DataFrame(pipret).to_csv(f'{OUT}/qc_retention_by_pip.tsv', sep='\t', index=False); pd.concat(cscov).to_csv(f'{OUT}/qc_credible_set_coverage.tsv.gz', sep='\t', index=False)
pd.DataFrame(meta).to_csv(f'{OUT}/qc_gwas_metadata_coverage.tsv', sep='\t', index=False); pd.DataFrame(sens).to_csv(f'{OUT}/qc_sensitivity_cov80.tsv', sep='\t', index=False); print('done')
