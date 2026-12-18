"""T1: power-adjusted coupling.
 (a) partial Spearman: per SNP, rank(beta) vs rank(TF expression) across tissues after regressing out ranked tissue
     covariates (GTEx v7 sample size, n eGenes, median |slope| of significant pairs); df = n - 2 - k. Then the original
     per-TF KS + 1,000-draw random-SNP null + BH. Variants: base (k=0, must reproduce), each covariate alone, all three,
     and 'all3 + median |beta| of the beta matrix'.
 (b) stratified expression permutation: for each TF keep its mapped SNPs, permute its expression profile across tissues
     WITHIN sample-size tertiles (1,000 perms), recompute the KS of the mapped SNPs -> empirical P, BH. Null keeps
     whatever part of the beta pattern tracks tissue sample size.
 (c) diagnostic: Spearman of each TF's expression profile with each covariate.
Outputs: results/T1_partial_summary.tsv, T1_partial_<variant>.tsv, T1_strat_perm.tsv, T1_tf_expr_vs_covariates.tsv, T1.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, t as t_dist
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

Y, mapped, keys, tissues, TFS = load_core()
rna_mean, rna_z = load_expression()
X = rna_z.loc[TFS, tissues].to_numpy(float)
cov = pd.read_csv(RES / "tissue_covariates.tsv", sep="\t").set_index("tissue").loc[tissues]
mb = pd.read_csv(RES / "tissue_median_abs_beta.tsv", sep="\t").set_index("tissue").loc[tissues]
cov["median_abs_beta_matrix"] = mb.median_abs_beta_all
o, sig29 = orig_29()
tested = [TFS.index(t) for t in o.TF]
groups = pattern_groups(np.isfinite(Y))
print("rows", len(Y), "missingness patterns", len(groups), flush=True)

VARS = {"base_k0": [], "n_samples": ["n_samples"], "n_egenes": ["n_egenes"], "median_abs_slope": ["median_abs_slope"],
        "all3": ["n_samples", "n_egenes", "median_abs_slope"],
        "all3_plus_matrix_beta": ["n_samples", "n_egenes", "median_abs_slope", "median_abs_beta_matrix"]}
K = {"n_patterns": len(groups), "covariates": cov.reset_index().to_dict("records")}
summ = []
for v, cols in VARS.items():
    C = cov[cols].to_numpy(float).T if cols else None
    _, P = partial_spearman(Y, X, C, groups=groups)
    s = ks_perm_table(P, mapped, TFS, tested, np.random.default_rng(SEED), label=v)
    s.to_csv(RES / f"T1_partial_{v}.tsv", sep="\t", index=False)
    sig = set(s.loc[s.FDR_BH < .05, "TF"])
    summ.append({"variant": v, "covariates": "+".join(cols) or "none", "n_TFs": len(s), "n_FDR_lt_0.05": len(sig),
                 "n_of_29_surviving": len(sig & sig29), "n_new_not_in_29": len(sig - sig29),
                 "n_delta_gt_0": int((s.delta_KS > 0).sum()), "lost_from_29": ",".join(sorted(sig29 - sig)),
                 "gained": ",".join(sorted(sig - sig29))})
    print(summ[-1], flush=True)
    del P
S = pd.DataFrame(summ); S.to_csv(RES / "T1_partial_summary.tsv", sep="\t", index=False)
K["partial"] = summ

# ---- (b) stratified permutation of the TF expression profile within sample-size tertiles ----
strata = pd.qcut(cov.n_samples.rank(method="first"), 3, labels=False).to_numpy()
K["strata"] = {t: int(s_) for t, s_ in zip(tissues, strata)}
rng = np.random.default_rng(20261210); NP = 1000
perm_idx = np.tile(np.arange(len(tissues)), (NP, 1))
for b in range(NP):
    for s_ in range(3):
        w = np.flatnonzero(strata == s_); perm_idx[b, w] = rng.permutation(w)
rows = []
for t in tested:
    idx = np.flatnonzero(mapped == t)
    Yt = Y[idx]; g = pattern_groups(np.isfinite(Yt))
    Pobs = np.full(len(idx), np.nan); Pnull = np.full((len(idx), NP), np.nan, np.float32)
    for cols, gi in g:
        nv = int(cols.sum()); df = nv - 2
        if nv < MIN_TISSUES: continue
        ci = np.flatnonzero(cols)
        ry = rankdata(Yt[np.ix_(gi, ci)], axis=1); ry = ry - ry.mean(1, keepdims=True)
        ny = np.sqrt((ry * ry).sum(1)); ry = ry / np.where(ny > 0, ny, np.nan)[:, None]
        xs = np.vstack([X[t]] + [X[t][perm_idx[b]] for b in range(NP)])[:, ci]
        rx = rankdata(xs, axis=1); rx = rx - rx.mean(1, keepdims=True); rx = rx / np.sqrt((rx * rx).sum(1))[:, None]
        r = np.clip(ry @ rx.T, -1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = 2 * t_dist.sf(np.abs(r) * np.sqrt(df / (1 - r ** 2)), df)
        Pobs[gi] = p[:, 0]; Pnull[gi] = p[:, 1:]
    ok = np.isfinite(Pobs) & (Pobs > 0)
    ob = ks_small_p(Pobs[ok])
    nul = np.array([ks_small_p(Pnull[np.isfinite(Pnull[:, b]) & (Pnull[:, b] > 0), b]) for b in range(NP)])
    rows.append({"TF": TFS[t], "n_eqtls": int(ok.sum()), "observed_KS": ob, "null_median_KS": float(np.median(nul)),
                 "delta_KS_strat": ob - float(np.median(nul)), "empirical_p": (1 + np.sum(nul >= ob)) / (NP + 1)})
    print("strat", rows[-1], flush=True)
SP = pd.DataFrame(rows); SP["FDR_BH"] = bh(SP.empirical_p.to_numpy()); SP["in_29"] = SP.TF.isin(sig29)
SP.to_csv(RES / "T1_strat_perm.tsv", sep="\t", index=False)
ss = set(SP.loc[SP.FDR_BH < .05, "TF"])
K["strat_perm"] = {"n_TFs": len(SP), "n_FDR_lt_0.05": len(ss), "n_of_29_surviving": len(ss & sig29),
                   "n_p_lt_0.05": int((SP.empirical_p < .05).sum()), "n_of_29_p_lt_0.05": int(((SP.empirical_p < .05) & SP.in_29).sum())}

# ---- (c) TF expression profile vs covariates ----
cr = []
for t in tested:
    r = {"TF": TFS[t], "in_29": TFS[t] in sig29}
    for c in ["n_samples", "n_egenes", "median_abs_slope", "median_abs_beta_matrix"]:
        rho, p = spearmanr(X[t], cov[c]); r[f"rho_{c}"] = rho; r[f"p_{c}"] = p
    cr.append(r)
CR = pd.DataFrame(cr); CR.to_csv(RES / "T1_tf_expr_vs_covariates.tsv", sep="\t", index=False)
from scipy.stats import mannwhitneyu
K["expr_cov_abs_rho_29_vs_45"] = {c: {"median_29": float(CR.loc[CR.in_29, f"rho_{c}"].abs().median()),
                                      "median_45": float(CR.loc[~CR.in_29, f"rho_{c}"].abs().median()),
                                      "mwu_p": float(mannwhitneyu(CR.loc[CR.in_29, f"rho_{c}"].abs(), CR.loc[~CR.in_29, f"rho_{c}"].abs()).pvalue)}
                                  for c in ["n_samples", "n_egenes", "median_abs_slope"]}
K["covariate_intercorrelation"] = cov[["n_samples", "n_egenes", "median_abs_slope", "median_abs_beta_matrix"]].corr("spearman").round(3).to_dict()
(RES / "T1.json").write_text(json.dumps(K, indent=1, default=float))
print(json.dumps(K, indent=1, default=float)); print("DONE")
