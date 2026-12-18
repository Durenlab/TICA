"""T2: motif-matched competitor-TF control.
For every mapped SNP (assigned TF a), competitors = other expression-filtered model TFs (the 90 TFS) whose motif the
SNP also changes (|delta_bind| > 0). Coupling of a SNP with a TF = two-sided Spearman P of beta vs that TF's expression
across the 23 tissues (cached from S00, identical to the original test).
  per SNP : d = -log10 P_assigned - mean_c(-log10 P_competitor)
  per TF  : one-sided Wilcoxon signed-rank (d > 0) over its SNPs with >= 1 competitor; median d
            competitor-null KS: observed KS of P_assigned vs 1,000 draws where each SNP contributes the P of ONE random
            competitor (same SNPs, same betas, only the TF differs) -> empirical P, BH  (= 'motif-matched null')
  sensitivity: competitors whose expression profile has |Spearman| < 0.5 with the assigned TF's profile
  overall : sign test across TFs, pooled SNP-level Wilcoxon, Fisher of per-TF P
Outputs: results/T2_competitor_per_TF.tsv, T2_competitor_per_TF_decorrelated.tsv, T2.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, combine_pvalues, spearmanr, mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

z = np.load(CACHE / "core_meta.npz", allow_pickle=True)
mapped, keys, TFS, mi = z["mapped"], z["keys"], list(z["TFS"]), z["mapped_rows"]
P = np.load(CACHE / "P_spear_mapped.npy")
a = mapped[mi].astype(int); k = keys[mi]
dz = np.load(CACHE / "delta_mapped.npz", allow_pickle=True)
dpos = pd.Series(np.arange(len(dz["snp"])), index=dz["snp"])
row = dpos.reindex(k).to_numpy()
okrow = np.isfinite(row)
print("mapped rows", len(k), "with delta", int(okrow.sum()), flush=True)
col = [list(dz["TFs"]).index(t) for t in TFS]
M = np.zeros((len(k), len(TFS)), bool)
M[okrow] = dz["D"][row[okrow].astype(int)][:, col] != 0
del dz
rna_mean, rna_z = load_expression()
E = rna_mean.loc[TFS].to_numpy(float)
EC = spearmanr(E.T).correlation          # TF x TF expression-profile correlation across tissues
o, sig29 = orig_29()
tested = [TFS.index(t) for t in o.TF]
LP = -np.log10(np.clip(P.astype(float), 1e-300, 1))
own = LP[np.arange(len(a)), a]
own_p = P[np.arange(len(a)), a].astype(float)


def run(Mc, tag, rng):
    Mc = Mc.copy(); Mc[np.arange(len(a)), a] = False
    Mc &= np.isfinite(LP)
    ncomp = Mc.sum(1)
    mean_c = np.where(ncomp > 0, np.where(Mc, LP, 0).sum(1) / np.maximum(ncomp, 1), np.nan)
    d = own - mean_c
    rows = []
    for t in tested:
        idx = np.flatnonzero((a == t) & (ncomp > 0) & np.isfinite(own) & (own_p > 0))
        if len(idx) < MIN_EQTL:
            rows.append({"TF": TFS[t], "n_snps_with_comp": len(idx)}); continue
        dd = d[idx]
        w = wilcoxon(dd, alternative="greater").pvalue if np.any(dd != 0) else 1.0
        comp_lists = [np.flatnonzero(Mc[i]) for i in idx]
        ob = ks_small_p(own_p[idx])
        nul = np.empty(N_PERM)
        lens = np.array([len(c) for c in comp_lists])
        flat = np.concatenate(comp_lists); start = np.r_[0, np.cumsum(lens)[:-1]]
        for b in range(N_PERM):
            pick = flat[start + (rng.random(len(idx)) * lens).astype(int)]
            nul[b] = ks_small_p(P[idx, pick].astype(float))
        rows.append({"TF": TFS[t], "n_snps_with_comp": len(idx), "median_n_comp": float(np.median(lens)),
                     "median_d_log10p": float(np.median(dd)), "mean_d_log10p": float(dd.mean()),
                     "frac_assigned_beats_mean_comp": float((dd > 0).mean()), "wilcoxon_p": w,
                     "KS_assigned": ob, "KS_comp_null_median": float(np.median(nul)), "delta_KS_vs_comp": ob - float(np.median(nul)),
                     "comp_null_empirical_p": (1 + np.sum(nul >= ob)) / (N_PERM + 1),
                     "median_expr_rho_assigned_vs_comp": float(np.median([EC[t, c] for c in flat]))})
        print(tag, rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R["in_29"] = R.TF.isin(sig29)
    R["wilcoxon_FDR"] = bh(R.wilcoxon_p.to_numpy()); R["comp_null_FDR"] = bh(R.comp_null_empirical_p.to_numpy())
    good = R.dropna(subset=["median_d_log10p"])
    allidx = np.flatnonzero(np.isin(a, tested) & (ncomp > 0) & np.isfinite(own) & (own_p > 0))
    S = {"n_TFs_tested": len(good), "n_snps": int(len(allidx)),
         "pooled_snp_wilcoxon_p": float(wilcoxon(d[allidx], alternative="greater").pvalue),
         "pooled_median_d": float(np.median(d[allidx])), "pooled_frac_d_gt_0": float((d[allidx] > 0).mean())}
    for lab, g in (("all", good), ("coupled29", good[good.in_29]), ("other45", good[~good.in_29])):
        npos = int((g.delta_KS_vs_comp > 0).sum())
        S[lab] = {"n": len(g), "n_delta_KS_vs_comp_gt_0": npos,
                  "sign_test_p": float(binomtest(npos, len(g), .5, alternative="greater").pvalue) if len(g) else None,
                  "n_comp_null_FDR_lt_0.05": int((g.comp_null_FDR < .05).sum()),
                  "n_comp_null_p_lt_0.05": int((g.comp_null_empirical_p < .05).sum()),
                  "n_wilcoxon_FDR_lt_0.05": int((g.wilcoxon_FDR < .05).sum()),
                  "n_median_d_gt_0": int((g.median_d_log10p > 0).sum()),
                  "fisher_comp_null_p": float(combine_pvalues(g.comp_null_empirical_p, method="fisher").pvalue) if len(g) else None}
    S["delta_KS_vs_comp_29_vs_45_mwu_p"] = float(mannwhitneyu(good[good.in_29].delta_KS_vs_comp, good[~good.in_29].delta_KS_vs_comp,
                                                              alternative="greater").pvalue)
    return R, S


K = {}
R, K["all_competitors"] = run(M, "all", np.random.default_rng(SEED))
R.to_csv(RES / "T2_competitor_per_TF.tsv", sep="\t", index=False)
Md = M & (np.abs(EC[a]) < 0.5)
R2, K["decorrelated_competitors"] = run(Md, "decor", np.random.default_rng(SEED + 1))
R2.to_csv(RES / "T2_competitor_per_TF_decorrelated.tsv", sep="\t", index=False)
K["frac_mapped_snps_with_any_competitor"] = float((M.sum(1) > 1).mean())
(RES / "T2.json").write_text(json.dumps(K, indent=1, default=float))
print(json.dumps(K, indent=1, default=float)); print("DONE")
