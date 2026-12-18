"""S03c / T3: cross-cell-type replication in TenK10K (only 3 cell types have full per-variant betas on disk:
CD4_Naive, B_naive, CD14_Mono). Per mapped SNP: gene = the gene with the smallest TenK10K P over the 3 cell types;
eligible if that P < 1e-4 and the gene's beta exists in all 3 cell types. TF expression per cell type = OneK1K pseudobulk
log2(CPM+1) (S03a); a TF is testable if max CPM >= 1 and its range across the 3 cell types >= 0.5 log2 units.
  A (sign-agnostic, analogue of the original): per SNP rho3 = Spearman(beta_alt, TF expression) over 3 cell types;
    per TF statistic = fraction of its SNPs with |rho3| = 1 (monotone), vs 2,000 same-size draws from eligible SNPs
    assigned to OTHER TFs (same TF expression vector) -> empirical P, BH.
  B (direction replication): among the TF's SNPs with GTEx Spearman P < 0.05 for that TF, fraction with
    sign(rho_GTEx) == sign(rho3), vs the same quantity for pool SNPs -> empirical P, BH.
Outputs: results/T3_tenk10k_per_TF.tsv, T3.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

CELLS = ["CD4_Naive", "B_naive", "CD14_Mono"]
z = np.load(CACHE / "core_meta.npz", allow_pickle=True)
mapped, keys, TFS, mi = z["mapped"], z["keys"], list(z["TFS"]), z["mapped_rows"]
Pg = np.load(CACHE / "P_spear_mapped.npy"); Rg = np.load(CACHE / "R_spear_mapped.npy")
a = mapped[mi].astype(int); k = keys[mi]
kpos = pd.Series(np.arange(len(k)), index=k)
o, sig29 = orig_29()
D = [pd.read_csv(CACHE / f"tenk10k_{c}.tsv.gz", sep="\t").assign(cell=c) for c in CELLS]
D = pd.concat(D, ignore_index=True)
best = D.loc[D.groupby("SNP").p.idxmin(), ["SNP", "gene", "p"]].rename(columns={"p": "min_p"})
best = best[best.min_p < 1e-4]
W = D.merge(best[["SNP", "gene"]], on=["SNP", "gene"]).pivot_table(index="SNP", columns="cell", values="beta_alt", aggfunc="first")[CELLS].dropna()
W = W[W.index.isin(kpos.index)]
row = kpos.loc[W.index].to_numpy()
B = W.to_numpy(); aa = a[row]
print("eligible SNPs", len(W), flush=True)
E = pd.read_csv(RES / "onek1k_pseudobulk_log2cpm_TFs.tsv", sep="\t", index_col=0)[CELLS]
rb = rankdata(B, axis=1)
rng = np.random.default_rng(20261210); NP = 2000
rows = []
for t in o.TF:
    ti = TFS.index(t)
    rec = {"TF": t, "in_29": t in sig29, "n_snps": int((aa == ti).sum())}
    if t not in E.index or E.loc[t].max() < 1 or E.loc[t].max() - E.loc[t].min() < 0.5:
        rec["testable"] = False; rows.append(rec); continue
    rec["testable"] = True; rec.update({f"log2cpm_{c}": float(E.loc[t, c]) for c in CELLS})
    rx = rankdata(E.loc[t].to_numpy()); rxc = rx - rx.mean()
    rho3 = ((rb - 2) @ rxc) / np.sqrt(((rb - 2) ** 2).sum(1) * (rxc ** 2).sum())
    own = np.flatnonzero(aa == ti); pool = np.flatnonzero(aa != ti)
    mono = np.abs(rho3) > 0.99
    if len(own) >= 5:
        ob = mono[own].mean(); nul = np.array([mono[rng.choice(pool, len(own), replace=False)].mean() for _ in range(NP)])
        rec.update({"frac_monotone": float(ob), "frac_monotone_pool": float(mono[pool].mean()), "pA": float((1 + (nul >= ob).sum()) / (NP + 1))})
    pg, rg = Pg[row, ti], Rg[row, ti]
    disc = np.isfinite(pg) & (pg < .05)
    conc = np.sign(rg) == np.sign(rho3)
    od, pd_ = own[disc[own]], pool[disc[pool]]
    rec["n_gtex_disc"] = len(od)
    if len(od) >= 5:
        ob = conc[od].mean(); nul = np.array([conc[rng.choice(pd_, len(od), replace=False)].mean() for _ in range(NP)])
        rec.update({"dir_concord": float(ob), "dir_concord_pool": float(conc[pd_].mean()), "pB": float((1 + (nul >= ob).sum()) / (NP + 1))})
    rows.append(rec); print(rec, flush=True)
R = pd.DataFrame(rows)
for c in ("pA", "pB"):
    if c in R: R[c.replace("p", "FDR_")] = bh(R[c].to_numpy())
R.to_csv(RES / "T3_tenk10k_per_TF.tsv", sep="\t", index=False)
T = R[R.testable == True]
K = {"cells": CELLS, "n_eligible_snps": int(len(W)), "n_TFs_testable": int(len(T)), "n_29_testable": int(T.in_29.sum())}
for lab, g in (("coupled29", T[T.in_29]), ("other45", T[~T.in_29])):
    K[lab] = {"n_testable": len(g), "n_with_A": int(g.pA.notna().sum()), "n_pA_lt_0.05": int((g.pA < .05).sum()),
              "n_FDR_A_lt_0.05": int((g.FDR_A < .05).sum()), "n_with_B": int(g.pB.notna().sum()),
              "n_pB_lt_0.05": int((g.pB < .05).sum()), "n_FDR_B_lt_0.05": int((g.FDR_B < .05).sum()),
              "n_concord_above_pool": int((g.dir_concord > g.dir_concord_pool).sum())}
(RES / "T3.json").write_text(json.dumps(K, indent=1, default=float)); print(json.dumps(K, indent=1, default=float)); print("DONE")
