"""f4: (a) fine-mapped eQTL top-1% fold enrichment across GTEx tissues, TICA vs tissue-matched ChromBPNet (same 50k universe subset);
(b) held-out-chromosome check: score each benchmark variant ONLY with the ChromBPNet fold whose test set contains its chromosome
(no training/test overlap at the region level) vs the 5-fold average used so far."""
import numpy as np, pandas as pd, json, glob
from sklearn.metrics import roc_auc_score as AUC
B = '${TICA_WORK}'; CB = f'{B}/chrombpnet_benchmark'; F = f'{CB}/followup_1110'; R = f'{CB}/results'
SS = f'{B}/Section6_new_finemap_test_1105/eqtl_report/results'
rng = np.random.default_rng(20261110)
z = np.load('${TICA_SCRATCH}/s6_rescore/scores_maf1_48tissues.npz', allow_pickle=True)
snp = z['snp'].astype(str); tis = list(z['tissues'].astype(str)); X = np.abs(z['X'].astype(np.float32)); sidx = pd.Series(np.arange(len(snp)), index=snp)
U = pd.read_csv(f'{F}/data/universe_50k_keys.tsv.gz', sep='\t').key.values
def pct(bg, s):
    bg = np.sort(bg[np.isfinite(bg)]); return (np.searchsorted(bg, s, 'left') + np.searchsorted(bg, s, 'right')) / 2 / len(bg)
def fold1(u, p): p = p[np.isfinite(p)]; return float((pct(u, p) >= 0.99).mean() / 0.01)
def fold_ci(u, p, nb=500):
    u, p = u[np.isfinite(u)], p[np.isfinite(p)]; e = fold1(u, p)
    bs = [fold1(rng.choice(u, len(u)), rng.choice(p, len(p))) for _ in range(nb)]
    return e, [float(x) for x in np.percentile(bs, [2.5, 97.5])]
def auc(p, n): p, n = p[np.isfinite(p)], n[np.isfinite(n)]; return float(AUC(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
TMAP = {'lung': 'Lung', 'thyroid': 'Thyroid', 'spleen': 'Spleen', 'stomach': 'Stomach', 'adrenal_gland': 'Adrenal_Gland', 'colon_transverse': 'Colon_Transverse',
        'colon_sigmoid': 'Colon_Sigmoid', 'muscle': 'Muscle_Skeletal', 'heart_left_ventricle': 'Heart_Left_Ventricle', 'nerve_tibial': 'Nerve_Tibial', 'pancreas': 'Pancreas',
        'artery_tibial': 'Artery_Tibial', 'liver': 'Liver', 'blood': 'Whole_Blood'}
CBM = {**{k: f'{k}_ATAC' for k in TMAP if k not in ('liver', 'blood')}, 'liver': 'liver_ATAC', 'blood': 'GM12878_ATAC'}
prov = json.load(open(f'{F}/results/chrombpnet_model_provenance.json')); shared = {r['experiment'] for r in json.load(open(f'{F}/results/tica_training_samples_provenance.json'))}
def load_cbp(m):
    fs = glob.glob(f'{R}/chrombpnet_scores_{m}.tsv.gz') or sorted(glob.glob(f'{R}/chrombpnet_scores_{m}_chunk*.tsv.gz'))
    return pd.concat([pd.read_csv(f, sep='\t') for f in fs]).set_index('key') if fs else None
rows = []
for short, t in TMAP.items():
    cb = load_cbp(CBM[short])
    if cb is None: print('missing', short); continue
    ssf = f'{SS}/snpsets_gtex-v10_ge_{short}.tsv.gz' if short not in ('liver', 'blood') else f'{B}/Section6_new_finemap_test_1105/eqtl_section_48tissues/section6_finemap/results/snpsets_gtex-v10_ge_{short}.tsv.gz'
    d = pd.read_csv(ssf, sep='\t'); pk = d[(d.set == 'CS') & (d.pip >= 0.5)].model_variant_key; bk = d[d.set == 'MAF_matched_bg'].model_variant_key
    pk = pk[pk.str.split(':').str[3].str.len().eq(1) & pk.str.split(':').str[4].str.len().eq(1)]; bk = bk[bk.str.split(':').str[3].str.len().eq(1) & bk.str.split(':').str[4].str.len().eq(1)]
    j = tis.index(t); tu = X[sidx.reindex(U).values.astype(int), j]; tp = X[sidx.reindex(pk).dropna().values.astype(int), j]; tb = X[sidx.reindex(bk).dropna().values.astype(int), j]
    cu, cp, cbg = cb.abs_logfc.reindex(U).values, cb.abs_logfc.reindex(pk).values, cb.abs_logfc.reindex(bk).values
    (ft, ftci), (fc, fcci) = fold_ci(tu, tp), fold_ci(cu, cp)
    key = short if short not in ('blood',) else 'blood(GM12878)'
    exp = prov.get(key, {}).get('training_experiment')
    rows.append({'tissue': t, 'short': short, 'n_pos': int(np.isfinite(tp).sum()), 'TICA_fold_top1': ft, 'TICA_CI': ftci, 'ChromBPNet_fold_top1': fc, 'ChromBPNet_CI': fcci,
                 'TICA_AUROC_vs_bg': auc(tp, tb), 'ChromBPNet_AUROC_vs_bg': auc(cp, cbg), 'chrombpnet_model': prov.get(key, {}).get('annotation'), 'chrombpnet_training_exp': exp,
                 'same_ATAC_experiment_as_TICA_training': exp in shared, 'chrombpnet_donor_aliases': prov.get(key, {}).get('donor_aliases', [])})
    print(t, round(ft, 2), round(fc, 2), flush=True)
pd.DataFrame(rows).to_csv(f'{F}/results/f4_tissue_fold_top1.tsv', sep='\t', index=False)
# ---- (b) held-out chromosome ----
SPLIT = {0: ['1', '3', '6'], 1: ['2', '8', '9', '16'], 2: ['4', '11', '12', '15'], 3: ['5', '10', '14', '18', '20', '22'], 4: ['7', '13', '17', '19', '21']}
c2f = {c: k for k, cs in SPLIT.items() for c in cs}
def heldout(cb):
    ch = pd.Series(cb.index.str.split(':').str[0], index=cb.index)
    fcol = ch.map(c2f).map(lambda k: f'logfc_fold_{k}' if pd.notna(k) else None)
    vals = np.full(len(cb), np.nan)
    for k in range(5):
        m = (fcol == f'logfc_fold_{k}').values; vals[m] = np.abs(cb[f'logfc_fold_{k}'].values[m])
    return pd.Series(vals, index=cb.index)
D = f'{CB}/data'
lab = pd.read_csv(f'{D}/labels_liver_caqtl.tsv.gz', sep='\t'); us = pd.read_csv(f'{D}/universe_sample.tsv.gz', sep='\t'); tk = pd.read_csv(f'{D}/labels_tenk10k_pip05.tsv.gz', sep='\t')
eq = {t: pd.read_csv(f'{D}/labels_eqtl_{t}.tsv.gz', sep='\t') for t in ['liver', 'blood']}
hrows = []
for m, sets in [('liver_ATAC_perfold', {'Liver caQTL': (lab.key[lab.is_pos == 1], lab.key[lab.in_sample == 1], lab.key[(lab.in_sample == 1) & (lab.is_pos == 0)]),
                                         'Liver eQTL PIP ≥ 0.5': (eq['liver'].key[(eq['liver'].set == 'CS') & (eq['liver'].pip >= 0.5)], us.key, eq['liver'].key[eq['liver'].set == 'MAF_matched_bg'])}),
                ('GM12878_ATAC_perfold', {'TenK10K PBMC caQTL PIP ≥ 0.5': (tk.key, us.key, us.key),
                                           'Blood eQTL PIP ≥ 0.5': (eq['blood'].key[(eq['blood'].set == 'CS') & (eq['blood'].pip >= 0.5)], us.key, eq['blood'].key[eq['blood'].set == 'MAF_matched_bg'])})]:
    cb = load_cbp(m)
    if cb is None: print('missing', m); continue
    ho = heldout(cb); avg = cb.abs_logfc
    for name, (kp, ku, kn) in sets.items():
        r = {'benchmark': name, 'model': m.replace('_perfold', '')}
        for lab_, s in [('5-fold average', avg), ('held-out fold only', ho)]:
            e, ci_ = fold_ci(s.reindex(ku).values, s.reindex(kp).values, 300)
            r[f'{lab_} fold_top1'] = e; r[f'{lab_} CI'] = ci_; r[f'{lab_} AUROC'] = auc(s.reindex(kp).values, s.reindex(kn).values)
        r['spearman_avg_vs_heldout'] = float(pd.Series(avg.reindex(ku).values).corr(pd.Series(ho.reindex(ku).values), method='spearman'))
        hrows.append(r); print(json.dumps(r), flush=True)
json.dump(hrows, open(f'{F}/results/f4_heldout_chromosome.json', 'w'), indent=1)
print('done')
