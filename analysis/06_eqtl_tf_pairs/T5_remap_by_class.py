"""T5: ReMap ChIP support of the assigned TF, expression-coupled (29) vs other (45) TFs.
ReMap CRM file and binding rule as fig6d_replacement_1203_v2 (F6D02): SNP (hg19, 1-based pos = key end) is bound by TF
X if a CRM with start < pos <= end lists X. Only TFs with ChIP data in ReMap and among the 74 tested TFs.
Per SNP: observed = assigned TF bound; expectations
   motif-matched : fraction of the SNP's motif-changing model TFs (|delta|>0, with ChIP) that are bound
   model-ChIP    : fraction of all model TFs with ChIP that are bound
Per TF: obs rate, expected rates, fold = obs/expected, one-sided Poisson-binomial P (10,000 sims).
Class comparison: Mann-Whitney on per-TF log2 fold (29 vs 45), pooled fold per class, and a TF-label permutation
(shuffle the 29/45 label across TFs, 10,000x) on the difference of pooled folds.
Outputs: results/T5_remap_per_TF.tsv, T5.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

z = np.load(CACHE / "core_meta.npz", allow_pickle=True)
mapped, keys, TFS, mi = z["mapped"], z["keys"], list(z["TFS"]), z["mapped_rows"]
a = mapped[mi].astype(int); k = keys[mi]
o, sig29 = orig_29()
TF190 = open(TF_ORDER).read().split()
crm = pd.read_csv(CRM, sep="\t", header=None, names=["chr", "start", "end", "tfs"], dtype={"chr": str})
crm["chr"] = crm.chr.str.replace("^chr", "", regex=True)
all_chip = set(",".join(crm.tfs).split(",")); model_chip = sorted(set(TF190) & all_chip)
mc_set = set(model_chip)
tested_chip = [t for t in o.TF if t in mc_set]
print("model TFs with ChIP", len(model_chip), "tested TFs with ChIP", len(tested_chip), flush=True)
sel = np.isin(a, [TFS.index(t) for t in tested_chip])
a, k = a[sel], k[sel]
parts = pd.Series(k).str.split(":", expand=True)
chrom, pos = parts[0].to_numpy(), parts[2].astype(np.int64).to_numpy()
crm_tfs = np.full(len(k), "", object)
n_overlap_crm = 0
for c, g in crm.groupby("chr"):
    ii = np.flatnonzero(chrom == c)
    if not len(ii): continue
    g = g.sort_values("start"); st, en, tf = g.start.to_numpy(), g.end.to_numpy(), g.tfs.to_numpy()
    n_overlap_crm += int((st[1:] < en[:-1]).sum())
    for back in range(0, 3):           # check the CRM whose start precedes pos and up to 2 earlier ones (overlaps)
        j = np.searchsorted(st, pos[ii], side="right") - 1 - back
        okj = j >= 0; jj = np.maximum(j, 0)
        hit = okj & (st[jj] < pos[ii]) & (pos[ii] <= en[jj])
        for q, h in zip(ii[hit], jj[hit]):
            crm_tfs[q] = tf[h] if not crm_tfs[q] else crm_tfs[q] + "," + tf[h]
del crm
print("overlapping CRM pairs", n_overlap_crm, flush=True)
dz = np.load(CACHE / "delta_mapped.npz", allow_pickle=True)
dpos = pd.Series(np.arange(len(dz["snp"])), index=dz["snp"]); row = dpos.reindex(k).to_numpy()
mc_cols = [list(dz["TFs"]).index(t) for t in model_chip]
Dmc = np.zeros((len(k), len(model_chip)), bool)
okr = np.isfinite(row); Dmc[okr] = dz["D"][row[okr].astype(int)][:, mc_cols] != 0
del dz
bound = np.zeros((len(k), len(model_chip)), bool); mpos = {t: i for i, t in enumerate(model_chip)}
for q, s in enumerate(crm_tfs):
    if s:
        for t in set(s.split(",")) & mc_set: bound[q, mpos[t]] = True
own_col = np.array([mpos[TFS[x]] for x in a])
obs = bound[np.arange(len(k)), own_col]
nm = Dmc.sum(1)
e_motif = np.where(nm > 0, (bound & Dmc).sum(1) / np.maximum(nm, 1), np.nan)
e_model = bound.mean(1)
rng = np.random.default_rng(20261210)
rows = []
for t in tested_chip:
    ix = np.flatnonzero(a == TFS.index(t)); r = {"TF": t, "in_29": t in sig29, "n_snps": len(ix), "obs_bound": int(obs[ix].sum()),
                                                   "obs_rate": float(obs[ix].mean())}
    for lab, e in (("motif", e_motif), ("model", e_model)):
        m = ix[np.isfinite(e[ix])]; ex = e[m].sum(); ob = obs[m].sum()
        sims = np.array([(rng.random(len(m)) < e[m]).sum() for _ in range(2000)]) if len(m) else np.array([0])
        r.update({f"exp_{lab}": float(ex), f"obs_{lab}_set": int(ob), f"fold_{lab}": float(ob / ex) if ex > 0 else np.nan,
                  f"p_{lab}": float((1 + (sims >= ob).sum()) / (len(sims) + 1))})
    rows.append(r); print(r, flush=True)
R = pd.DataFrame(rows); R["FDR_motif"] = bh(R.p_motif.to_numpy()); R["FDR_model"] = bh(R.p_model.to_numpy())
R.to_csv(RES / "T5_remap_per_TF.tsv", sep="\t", index=False)
K = {"n_model_TFs_with_ChIP": len(model_chip), "n_tested_TFs_with_ChIP": len(tested_chip),
     "n_29_with_ChIP": int(R.in_29.sum()), "n_45_with_ChIP": int((~R.in_29).sum()), "n_snps": int(len(k)),
     "frac_snps_in_any_CRM": float((crm_tfs != "").mean()), "overlapping_CRM_pairs": n_overlap_crm}
for lab in ("motif", "model"):
    D = {}
    for cl, g in (("coupled29", R[R.in_29]), ("other45", R[~R.in_29])):
        D[cl] = {"pooled_fold": float(g[f"obs_{lab}_set"].sum() / g[f"exp_{lab}"].sum()), "median_fold": float(g[f"fold_{lab}"].median()),
                 "n_fold_gt_1": int((g[f"fold_{lab}"] > 1).sum()), "n_FDR_lt_0.05": int((g[f"FDR_{lab}"] < .05).sum()), "n": len(g)}
    lf = np.log2(R[f"fold_{lab}"].replace(0, np.nan))
    D["mwu_log2fold_29_gt_45_p"] = float(mannwhitneyu(lf[R.in_29].dropna(), lf[~R.in_29].dropna(), alternative="greater").pvalue)
    obsdiff = D["coupled29"]["pooled_fold"] - D["other45"]["pooled_fold"]
    lab_arr = R.in_29.to_numpy(); ob_, ex_ = R[f"obs_{lab}_set"].to_numpy(), R[f"exp_{lab}"].to_numpy()
    sims = []
    for _ in range(10000):
        p = rng.permutation(lab_arr); sims.append(ob_[p].sum() / ex_[p].sum() - ob_[~p].sum() / ex_[~p].sum())
    D["label_perm_p_pooled_fold_diff"] = float((1 + np.sum(np.array(sims) >= obsdiff)) / 10001)
    K[lab] = D
(RES / "T5.json").write_text(json.dumps(K, indent=1, default=float)); print(json.dumps(K, indent=1, default=float)); print("DONE")
