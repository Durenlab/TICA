"""S00: build the cache (beta matrix restricted to the 23 TF-expression tissues + SNP->TF mapping) and reproduce the
29 expression-coupled TFs exactly (same inputs, statistic, null, seed and RNG consumption order as 04_fig5_rerun.py:
Pearson permutations are drawn first, then Spearman, from one default_rng(2026)).
Also checks that the vectorised pattern-group Spearman (used by T1/T4) equals the original row-wise Spearman.
Outputs: results/cache/{core_meta.npz, Y_beta23.npy, P_spear_mapped.npy, R_spear_mapped.npy}
         results/T0_reproduction_spearman.tsv, results/T0_reproduction.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

CHUNK = 100_000
rna_mean, rna_z = load_expression()
mp = pd.read_csv(MAPPING, sep="\t", usecols=["SNP", "TF_tri_sum"]).dropna(subset=["TF_tri_sum"])
u = set(pd.read_csv(UNIVERSE, sep="\t").SNP)
mp = mp[mp.SNP.isin(u)]
mp[KEYS] = mp.SNP.str.split(":", expand=True)
mp = norm(mp.rename(columns={"TF_tri_sum": "mapped_tf"}))[KEYS + ["mapped_tf"]].drop_duplicates(KEYS)
TFS = sorted(set(mp.mapped_tf) & set(rna_z.dropna().index))
print(f"mapped SNPs: {len(mp):,}; TFs: {len(TFS)}", flush=True)
header = pd.read_csv(BETA, sep="\t", nrows=0).columns
tissues = [x for x in header if x in rna_z.columns]
print("tissues", len(tissues), tissues, flush=True)
Xz = rna_z.loc[TFS, tissues].to_numpy(float)
tf_pos = {t: i for i, t in enumerate(TFS)}

Ys, maps, keys, PP, PS, RS = [], [], [], [], [], []
for k, chunk in enumerate(pd.read_csv(BETA, sep="\t", chunksize=CHUNK, low_memory=False), 1):
    chunk = norm(chunk).dropna(subset=KEYS).merge(mp, on=KEYS, how="left")
    Y = chunk[tissues].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid = np.isfinite(Y)
    Yr = pd.DataFrame(np.where(valid, Y, np.nan)).rank(axis=1).to_numpy(float)
    pp = np.full((len(Y), len(TFS)), np.nan, np.float32); ps = pp.copy(); rs = pp.copy()
    for t, tf in enumerate(TFS):
        x = Xz[t]
        _, p_p = corr_rows(np.broadcast_to(x, Y.shape), Y)
        r_s, p_s = spearman_rows(x, Y, Yr, valid & np.isfinite(x)[None, :])
        pp[:, t], ps[:, t], rs[:, t] = p_p, p_s, r_s
    Ys.append(Y); PP.append(pp); PS.append(ps); RS.append(rs)
    maps.append(chunk.mapped_tf.map(tf_pos).fillna(-1).astype(np.int16).to_numpy())
    keys.append((chunk.chr.astype(str) + ":" + chunk.start.astype("int64").astype(str) + ":" + chunk.end.astype("int64").astype(str)
                 + ":" + chunk.ref + ":" + chunk.alt).to_numpy())
    print(f"chunk {k}", flush=True)
Y = np.vstack(Ys); del Ys
PP = np.vstack(PP); PS = np.vstack(PS); RS = np.vstack(RS)
mapped = np.concatenate(maps); keys = np.concatenate(keys)
print("rows", len(Y), "mapped rows", int((mapped >= 0).sum()), flush=True)

# ---- exact replication of the permutation step (Pearson first, then Spearman, one RNG) ----
rng = np.random.default_rng(SEED)
summ = {}
for m, P in (("pearson", PP), ("spearman", PS)):
    summ[m] = ks_perm_table(P, mapped, TFS, range(len(TFS)), rng, label=m)
s = summ["spearman"].sort_values("delta_KS", ascending=False).reset_index(drop=True)
s.to_csv(RES / "T0_reproduction_spearman.tsv", sep="\t", index=False)
summ["pearson"].to_csv(RES / "T0_reproduction_pearson.tsv", sep="\t", index=False)
o, sig29 = orig_29()
mm = s.merge(o, on="TF", suffixes=("_new", "_orig"))
rep = {"n_TFs_tested": int(len(s)), "n_FDR_lt_0.05": int((s.FDR_BH < .05).sum()),
       "n_orig_FDR_lt_0.05": len(sig29), "same_TF_set": set(s.TF) == set(o.TF),
       "same_significant_set": set(s.loc[s.FDR_BH < .05, "TF"]) == sig29,
       "max_abs_diff_empirical_p": float((mm.empirical_p_new - mm.empirical_p_orig).abs().max()),
       "max_abs_diff_delta_KS": float((mm.delta_KS_new - mm.delta_KS_orig).abs().max()),
       "max_abs_diff_n_eqtls": int((mm.n_eqtls_new - mm.n_eqtls_orig).abs().max()),
       "n_rows_beta": int(len(Y)), "n_mapped_rows_TFS": int((mapped >= 0).sum()), "n_tissues": len(tissues),
       "tissues": tissues, "n_TFS_mapped_expr_filtered": len(TFS)}

# ---- check: pattern-group Spearman == original row-wise Spearman ----
sub = np.random.default_rng(1).choice(len(Y), 50_000, replace=False)
r2, p2 = partial_spearman(Y[sub], Xz)
d = np.abs(p2 - PS[sub]); rep["pattern_vs_orig_spearman_max_abs_p_diff"] = float(np.nanmax(d))
rep["pattern_vs_orig_nan_mismatch"] = int((np.isnan(p2) != np.isnan(PS[sub])).sum())
print(json.dumps(rep, indent=1), flush=True)
(RES / "T0_reproduction.json").write_text(json.dumps(rep, indent=1))

np.save(CACHE / "Y_beta23.npy", Y)
mi = np.flatnonzero(mapped >= 0)
np.save(CACHE / "P_spear_mapped.npy", PS[mi]); np.save(CACHE / "R_spear_mapped.npy", RS[mi])
np.savez(CACHE / "core_meta.npz", mapped=mapped, keys=keys, tissues=np.array(tissues), TFS=np.array(TFS), mapped_rows=mi)
rna_mean.loc[TFS, tissues].to_csv(RES / "TF_expression_log2_23tissues.tsv", sep="\t")
pd.DataFrame({"tissue": tissues, "median_abs_beta_all": np.nanmedian(np.abs(Y), 0),
              "median_abs_beta_mapped": np.nanmedian(np.abs(Y[mi]), 0)}).to_csv(RES / "tissue_median_abs_beta.tsv", sep="\t", index=False)
print("DONE")
