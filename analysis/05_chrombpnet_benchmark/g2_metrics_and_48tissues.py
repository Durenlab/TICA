"""g2 (2026-11-11, Hui items 2-3).
(A) One table, every benchmark, both methods, SAME positives/negatives/universe:
    top-x% fold (0.1/1/5/10%) where EACH method uses ITS OWN top-x% cut-off from its own score distribution on the universe sample
    (ChromBPNet top 1% = SNPs above ChromBPNet's 99th percentile; never TICA's top-1% SNP set), AUROC, AUPR ratio (AP / prevalence),
    partial AUROC (McClish-standardised, FPR <= 1% and <= 10%), with paired bootstrap CIs of TICA - ChromBPNet.
    Plus: the 99th-percentile cut-offs, and the overlap of the two methods' top-1% sets (universe Jaccard; positives in both).
    Benchmarks: liver caQTL (lead caPeak SNPs, not fine-mapped), TenK10K PBMC caQTL SuSiE PIP>=0.5 / >=0.95 (fine-mapped caQTL),
    GTEx v10 SuSiE eQTL PIP>=0.5 in liver, whole blood and 12 tissues with a tissue-matched ENCODE ChromBPNet model.
(B) TICA alone, all 48 GTEx tissues: top-1% fold of SuSiE PIP>=0.5 eQTLs (same 50k universe; and the full ~2.4M universe), AUROC and
    AUPR ratio vs the MAF-matched background -> supplementary table."""
import numpy as np, pandas as pd, json, glob
from sklearn.metrics import roc_auc_score as AUC, average_precision_score as AP
B = '${TICA_WORK}'; CB = f'{B}/chrombpnet_benchmark'; D, R = f'{CB}/data', f'{CB}/results'
F = f'{CB}/followup_1111'; S6 = f'{B}/Section6_new_finemap_test_1105'
SS, SS48 = f'{S6}/eqtl_report/results', f'{S6}/eqtl_section_48tissues/section6_finemap/results'
rng = np.random.default_rng(20261111); NB = 200; TOPS = [0.001, 0.01, 0.05, 0.10]

z = np.load('${TICA_SCRATCH}/s6_rescore/scores_maf1_48tissues.npz', allow_pickle=True)
snp = z['snp'].astype(str); TIS = list(z['tissues'].astype(str)); X = np.abs(z['X'].astype(np.float32)); sidx = pd.Series(np.arange(len(snp)), index=snp)
print('npz', X.shape, flush=True)
us = pd.read_csv(f'{D}/universe_sample.tsv.gz', sep='\t'); U50 = us.key.values[:50000]


def tica(keys, t):
    i = sidx.reindex(keys).values; out = np.full(len(keys), np.nan, np.float32); ok = np.isfinite(i)
    out[ok] = X[i[ok].astype(int), TIS.index(t)]; return out


def load_cbp(m):
    fs = glob.glob(f'{R}/chrombpnet_scores_{m}.tsv.gz') or sorted(glob.glob(f'{R}/chrombpnet_scores_{m}_chunk*.tsv.gz'))
    return pd.concat([pd.read_csv(f, sep='\t', usecols=['key', 'abs_logfc']) for f in fs]).drop_duplicates('key').set_index('key').abs_logfc


def pct(bg, s):
    bg = np.sort(bg[np.isfinite(bg)]); return (np.searchsorted(bg, s, 'left') + np.searchsorted(bg, s, 'right')) / 2 / len(bg)


def metrics(u, p, n):
    """u: universe scores, p: positives, n: negatives (all finite)."""
    pp = pct(u, p); y = np.r_[np.ones(len(p)), np.zeros(len(n))]; s = np.r_[p, n]
    r = {f'fold_top{x * 100:g}%': float((pp >= 1 - x).mean() / x) for x in TOPS}
    r.update(AUROC=float(AUC(y, s)), AUPR_ratio=float(AP(y, s) / y.mean()), pAUROC_fpr01=float(AUC(y, s, max_fpr=0.01)),
             pAUROC_fpr10=float(AUC(y, s, max_fpr=0.10)))
    return r


KEYM = ['fold_top1%', 'AUROC', 'AUPR_ratio', 'pAUROC_fpr01']


def compare(name, posdef, ku, kp, kn, tu, tp, tn, cu, cp, cn, model):
    """paired over SNPs: keep SNPs scored by both methods."""
    okU, okP, okN = np.isfinite(tu) & np.isfinite(cu), np.isfinite(tp) & np.isfinite(cp), np.isfinite(tn) & np.isfinite(cn)
    tu, cu, tp, cp, tn, cn = tu[okU], cu[okU], tp[okP], cp[okP], tn[okN], cn[okN]
    mt, mc = metrics(tu, tp, tn), metrics(cu, cp, cn)
    thr_t, thr_c = np.quantile(tu, 0.99), np.quantile(cu, 0.99)
    topT, topC = tu >= thr_t, cu >= thr_c
    pT, pC = pct(tu, tp) >= 0.99, pct(cu, cp) >= 0.99
    d = {k: [] for k in KEYM}
    for _ in range(NB):
        iu, ip, in_ = rng.integers(0, len(tu), len(tu)), rng.integers(0, len(tp), len(tp)), rng.integers(0, len(tn), len(tn))
        a, b = metrics(tu[iu], tp[ip], tn[in_]), metrics(cu[iu], cp[ip], cn[in_])
        for k in KEYM: d[k].append(a[k] - b[k])
    row = {'benchmark': name, 'positives': posdef, 'chrombpnet_model': model, 'n_pos': int(len(tp)), 'n_neg': int(len(tn)), 'n_universe': int(len(tu))}
    for k in mt: row[f'TICA {k}'] = mt[k]; row[f'ChromBPNet {k}'] = mc[k]
    for k in KEYM:
        lo, hi = np.percentile(d[k], [2.5, 97.5]); row[f'diff {k}'] = mt[k] - mc[k]; row[f'diff {k} CI'] = f'{lo:.3g} to {hi:.3g}'
        row[f'diff {k} sig'] = bool(lo > 0 or hi < 0)
    row.update({'TICA 99th pct cut-off': float(thr_t), 'ChromBPNet 99th pct cut-off': float(thr_c),
                'universe top1% Jaccard': float((topT & topC).sum() / (topT | topC).sum()),
                'pos in TICA top1%': int(pT.sum()), 'pos in ChromBPNet top1%': int(pC.sum()), 'pos in both top1%': int((pT & pC).sum()),
                'universe spearman TICA vs ChromBPNet': float(pd.Series(tu).corr(pd.Series(cu), method='spearman'))})
    print(name, posdef, {k: round(row[f'TICA {k}'], 3) for k in KEYM}, {k: round(row[f'ChromBPNet {k}'], 3) for k in KEYM}, flush=True)
    return row


rows = []
# ---- caQTL
lab = pd.read_csv(f'{D}/labels_liver_caqtl.tsv.gz', sep='\t'); Uc = lab[lab.in_sample == 1]; Pc = lab[lab.is_pos == 1]; Nc = Uc[Uc.is_pos == 0]
cl = load_cbp('liver_ATAC'); cg = load_cbp('GM12878_ATAC')
rows.append(compare('Liver caQTL', 'caPeak lead SNP (q<0.05; not fine-mapped)', None, None, None, Uc.tica.values, Pc.tica.values, Nc.tica.values,
                    cl.reindex(Uc.key).values, cl.reindex(Pc.key).values, cl.reindex(Nc.key).values, 'liver_ATAC'))
tk = pd.read_csv(f'{D}/labels_tenk10k_pip05.tsv.gz', sep='\t')
for thr in (0.5, 0.95):
    Pt = tk[tk.pip >= thr]
    rows.append(compare('TenK10K PBMC caQTL (fine-mapped)', f'SuSiE PIP>={thr}', None, None, None, us.tica_Whole_Blood.values, Pt.tica_Whole_Blood.values,
                        us.tica_Whole_Blood.values, cg.reindex(us.key).values, cg.reindex(Pt.key).values, cg.reindex(us.key).values, 'GM12878_ATAC'))
# ---- eQTL, 14 tissues (same sets as followup_1110/f4)
TMAP = {'liver': 'Liver', 'blood': 'Whole_Blood', 'lung': 'Lung', 'thyroid': 'Thyroid', 'spleen': 'Spleen', 'stomach': 'Stomach', 'adrenal_gland': 'Adrenal_Gland',
        'colon_transverse': 'Colon_Transverse', 'colon_sigmoid': 'Colon_Sigmoid', 'muscle': 'Muscle_Skeletal', 'heart_left_ventricle': 'Heart_Left_Ventricle',
        'nerve_tibial': 'Nerve_Tibial', 'pancreas': 'Pancreas', 'artery_tibial': 'Artery_Tibial'}
CBM = {**{k: f'{k}_ATAC' for k in TMAP}, 'liver': 'liver_ATAC', 'blood': 'GM12878_ATAC'}
snv = lambda k: k[k.str.split(':').str[3].str.len().eq(1) & k.str.split(':').str[4].str.len().eq(1)]


def sets(short):
    f = f'{SS48}/snpsets_gtex-v10_ge_{short}.tsv.gz' if short in ('liver', 'blood') else f'{SS}/snpsets_gtex-v10_ge_{short}.tsv.gz'
    d = pd.read_csv(f, sep='\t'); return snv(d[(d.set == 'CS') & (d.pip >= 0.5)].model_variant_key), snv(d[d.set == 'MAF_matched_bg'].model_variant_key)


for short, t in TMAP.items():
    cb = cl if short == 'liver' else cg if short == 'blood' else load_cbp(CBM[short])
    pk, bk = sets(short)
    rows.append(compare(f'GTEx eQTL {t}', 'SuSiE PIP>=0.5', None, None, None, tica(U50, t), tica(pk.values, t), tica(bk.values, t),
                        cb.reindex(U50).values, cb.reindex(pk).values, cb.reindex(bk).values, CBM[short]))
A = pd.DataFrame(rows); A.to_csv(f'{F}/results/g2_unified_metrics.tsv', sep='\t', index=False)

# ---- (B) TICA, all 48 tissues
cen = pd.read_csv(f'{SS}/eqtl_tissue_census.tsv', sep='\t')
allpct_cache = {}
rows = []
for _, c in cen.iterrows():
    t, short = c.model_tissue, c.tissue
    if t not in TIS: continue
    f = glob.glob(f'{SS}/snpsets_gtex-v10_ge_{short}.tsv.gz') or glob.glob(f'{SS48}/snpsets_gtex-v10_ge_{short}.tsv.gz')
    if not f: print('no snpsets', short); continue
    d = pd.read_csv(f[0], sep='\t'); pk = snv(d[(d.set == 'CS') & (d.pip >= 0.5)].model_variant_key); bk = snv(d[d.set == 'MAF_matched_bg'].model_variant_key)
    tp, tb, tu = tica(pk.values, t), tica(bk.values, t), tica(U50, t)
    tp, tb, tu = tp[np.isfinite(tp)], tb[np.isfinite(tb)], tu[np.isfinite(tu)]
    if len(tp) < 10: continue
    m = metrics(tu, tp, tb)
    bs = [metrics(tu[rng.integers(0, len(tu), len(tu))], tp[rng.integers(0, len(tp), len(tp))], tb[rng.integers(0, len(tb), len(tb))])['fold_top1%'] for _ in range(NB)]
    full = X[:, TIS.index(t)]; thr = np.quantile(full, 0.99)
    rows.append({'GTEx tissue': t, 'n_PIP>=0.5': int(len(tp)), 'n_MAF_matched_bg': int(len(tb)), 'TICA fold top1% (50k universe)': m['fold_top1%'],
                 'CI lo': float(np.percentile(bs, 2.5)), 'CI hi': float(np.percentile(bs, 97.5)),
                 'TICA fold top1% (all scored SNPs)': float((tp >= thr).mean() / 0.01), 'n_PIP>=0.5 in top1%': int((pct(tu, tp) >= 0.99).sum()),
                 'TICA fold top5%': m['fold_top5%'], 'TICA AUROC vs MAF-matched bg': m['AUROC'], 'TICA AUPR ratio vs bg': m['AUPR_ratio'],
                 'ChromBPNet tissue-matched model in main comparison': t in TMAP.values()})
    print(t, round(m['fold_top1%'], 2), flush=True)
Bt = pd.DataFrame(rows).sort_values('TICA fold top1% (50k universe)', ascending=False)
Bt.to_csv(f'{F}/results/g2_supp_table_TICA_top1pct_48tissues.tsv', sep='\t', index=False)
pd.set_option('display.width', 250)
print(A[['benchmark', 'positives', 'n_pos'] + [f'{m} {k}' for k in KEYM for m in ('TICA', 'ChromBPNet')]].round(3).to_string(index=False))
print(Bt.round(3).to_string(index=False))
