"""T4: held-out tissue replication. 100 random splits of the 23 tissues into A (12) and B (11).
Per split and TF (74 tested TFs): Spearman of beta vs TF expression computed separately within A and within B
(ranks within each half).
  dKS_A, p_A / dKS_B, p_B : original KS statistic on the TF's mapped SNPs vs 200 random draws from a fixed pool of
                           150,000 random beta rows (TF's own SNPs excluded)  -> per-half empirical P
  held-out direction      : among the TF's SNPs with p_A < 0.05, mean of sign(rho_A) * rho_B (does the direction
                           learned in A predict the beta ranking in B?), minus the same quantity in the pool
Per TF: fraction of splits with p_A < .05, with p_B < .05, P(p_B<.05 | p_A<.05), mean dKS_B, mean direction excess,
fraction of splits with excess > 0.
Outputs: results/T4_heldout_per_TF.tsv, T4_heldout_splits_long.tsv.gz, T4.json"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

NS, NPOOL, NP = int(os.environ.get("NSPLIT", 100)), 150_000, 200
Y, mapped, keys, tissues, TFS = load_core()
rna_mean, rna_z = load_expression()
X = rna_z.loc[TFS, tissues].to_numpy(float)
o, sig29 = orig_29()
tested = [TFS.index(t) for t in o.TF]
rng0 = np.random.default_rng(7)
pool = rng0.choice(np.flatnonzero(np.isfinite(Y).sum(1) >= 20), NPOOL, replace=False)
mrows = np.flatnonzero(np.isin(mapped, tested))
rows = np.unique(np.r_[mrows, pool])
Ysub = Y[rows]; msub = mapped[rows]; inpool = np.isin(rows, pool)
del Y
NT = len(tissues)
splits = [np.sort(np.random.default_rng(1000 + s).permutation(NT)[:12]) for s in range(NS)]


def one(s):
    A = splits[s]; B = np.setdiff1d(np.arange(NT), A)
    rng = np.random.default_rng(5000 + s)
    rA, pA = partial_spearman(Ysub[:, A], X[:, A])
    rB, pB = partial_spearman(Ysub[:, B], X[:, B])
    out = []
    for t in tested:
        own = np.flatnonzero(msub == t); pl = np.flatnonzero(inpool & (msub != t))
        rec = {"split": s, "TF": TFS[t]}
        for h, P in (("A", pA), ("B", pB)):
            po = P[own, t]; po = po[np.isfinite(po) & (po > 0)]
            pp = P[pl, t]; pp = pp[np.isfinite(pp) & (pp > 0)]
            if len(po) < MIN_EQTL:
                rec[f"dKS_{h}"] = np.nan; rec[f"p_{h}"] = np.nan; continue
            ob = ks_small_p(po); nul = np.array([ks_small_p(rng.choice(pp, len(po), replace=False)) for _ in range(NP)])
            rec[f"dKS_{h}"] = ob - np.median(nul); rec[f"p_{h}"] = (1 + np.sum(nul >= ob)) / (NP + 1)
        def conc(ix):
            sel = ix[np.isfinite(pA[ix, t]) & (pA[ix, t] < .05) & np.isfinite(rB[ix, t])]
            return (float(np.mean(np.sign(rA[sel, t]) * rB[sel, t])) if len(sel) else np.nan), len(sel)
        rec["dir_own"], rec["n_disc_A"] = conc(own); rec["dir_pool"], _ = conc(pl)
        rec["dir_excess"] = rec["dir_own"] - rec["dir_pool"]
        out.append(rec)
    print("split", s, flush=True)
    return out


with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pw:
    L = pd.DataFrame([r for res in pw.map(one, range(NS)) for r in res])
L.to_csv(RES / "T4_heldout_splits_long.tsv.gz", sep="\t", index=False)
g = L.groupby("TF")
T = pd.DataFrame({"frac_sig_A": g.p_A.apply(lambda v: np.mean(v < .05)), "frac_sig_B": g.p_B.apply(lambda v: np.mean(v < .05)),
                  "mean_dKS_B": g.dKS_B.mean(), "mean_dir_excess": g.dir_excess.mean(),
                  "frac_splits_dir_excess_gt0": g.dir_excess.apply(lambda v: np.mean(v > 0))})
T["P_sigB_given_sigA"] = L.assign(sa=L.p_A < .05, sb=L.p_B < .05).groupby("TF").apply(
    lambda d: d.sb[d.sa].mean() if d.sa.any() else np.nan)
T = T.reset_index(); T["in_29"] = T.TF.isin(sig29)
T["replicates"] = (T.frac_sig_B >= .5)
T = T.sort_values("frac_sig_B", ascending=False); T.to_csv(RES / "T4_heldout_per_TF.tsv", sep="\t", index=False)
K = {"n_splits": NS, "pool_size": NPOOL, "n_perm_per_half": NP}
for lab, d in (("coupled29", T[T.in_29]), ("other45", T[~T.in_29])):
    K[lab] = {"n": len(d), "median_frac_sig_B": float(d.frac_sig_B.median()), "n_frac_sig_B_ge_0.5": int((d.frac_sig_B >= .5).sum()),
              "median_P_sigB_given_sigA": float(d.P_sigB_given_sigA.median()), "median_mean_dir_excess": float(d.mean_dir_excess.median()),
              "n_dir_excess_gt0_in_ge_90pct_splits": int((d.frac_splits_dir_excess_gt0 >= .9).sum())}
LL = L.assign(sa=L.p_A < .05, sb=L.p_B < .05)
K["overall_P_sigB_given_sigA"] = float(LL.sb[LL.sa].mean()); K["overall_P_sigB_given_not_sigA"] = float(LL.sb[~LL.sa & LL.p_A.notna()].mean())
per_split = LL[LL.TF.isin(sig29)].groupby("split").sb.mean()
K["per_split_frac_of_29_sig_in_B"] = {"median": float(per_split.median()), "q05": float(per_split.quantile(.05)), "q95": float(per_split.quantile(.95))}
(RES / "T4.json").write_text(json.dumps(K, indent=1, default=float)); print(json.dumps(K, indent=1, default=float)); print("DONE")
