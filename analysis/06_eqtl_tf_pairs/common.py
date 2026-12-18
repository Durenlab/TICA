"""Shared helpers for Section6_eQTL_TF_robustness_1210 (read-only on all inputs; writes only under ROOT).

Original Fig 6 (old Fig 5b) per-TF test, reconstructed from
  Section6_new_finemap_test_1105/eqtl_section_48tissues/scripts/S04_fig5bcde_chain.sh ->
  mirror/1029_figure_revision/ablation_mapping/scripts/04_fig5_rerun.py (MAP_VERSION=tri_sum, SNP_SET=old0924, XVAR=expr)
  -> 14_fig5_spearman.py (TFs with >= 11 SNPs, BH) -> Figures_48tissues_1107/tables/Fig5b_spearman_all_TFs_23tissues.tsv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as t_dist

ROOT = Path("${TICA_WORK}/Section6_eQTL_TF_robustness_1210")
RES, FIG, CACHE = ROOT / "results", ROOT / "figures", ROOT / "results" / "cache"
PROJ = Path("${TICA_WORK}")
MIRROR = PROJ / "Section6_new_finemap_test_1105/eqtl_section_48tissues/mirror/1029_figure_revision/ablation_mapping"
MAPPING = MIRROR / "tables/snp_tf_mapping_ablation_v2.tsv.gz"
UNIVERSE = MIRROR / "tables/old_0924_snp_universe.tsv.gz"
BETA = Path("${TICA_SCRATCH}/s6_rescore/beta_matrix_48/final/eQTL_beta_full.tsv")   # BETA_PATH of the 48-tissue chain
RNA_BASE = Path("${TICA_HOME}/openness")
ORIG_TABLE = PROJ / "Figures_48tissues_1107/tables/Fig5b_spearman_all_TFs_23tissues.tsv"
DELTA_DIR = Path("${TICA_PALMETTO}/variants/test_on_all_REs/delta_cut")
TF_ORDER = Path("${TICA_PALMETTO}/variants/test_on_all_REs/TF_order.txt")
CRM = Path("${TICA_PALMETTO}/0608_tri_retrain/data/chip_crm_190TF.bed")
GTEX_V7 = Path("${TICA_DATA}/GTEx/eQTL/GTEx_Analysis_v7_eQTL")
MIN_TISSUES, MIN_EQTL, SEED, N_PERM = 3, 11, 2026, 1000
KEYS = ["chr", "start", "end", "ref", "alt"]
CTYPE_TO_TISSUE = {
    "testis": "Testis", "stomach": "Stomach", "ovary": "Ovary", "rightlobeofliver": "Liver",
    "bodyofpancreas": "Pancreas", "transversecolon": "Colon_Transverse", "sigmoidcolon": "Colon_Sigmoid",
    "Peyer'spatch": "Small_Intestine_Terminal_Ileum", "tibialnerve": "Nerve_Tibial",
    "thoracicaorta": "Artery_Aorta", "thyroidgland": "Thyroid", "heartleftventricle": "Heart_Left_Ventricle",
    "spleen": "Spleen", "subcutaneousadiposetissue": "Adipose_Subcutaneous", "prostategland": "Prostate",
    "adrenalgland": "Adrenal_Gland", "gastroesophagealsphincter": "Esophagus_Gastroesophageal_Junction",
    "esophagusmuscularismucosa": "Esophagus_Muscularis", "rightatriumauricularregion": "Heart_Atrial_Appendage",
    "esophagussquamousepithelium": "Esophagus_Mucosa", "breastepithelium": "Breast_Mammary_Tissue",
    "omentalfatpad": "Adipose_Visceral_Omentum", "gastrocnemiusmedialis": "Muscle_Skeletal",
}


def load_expression():
    """-> rna_mean (TF x tissue, mean log2(x+1)), rna_z (row z-scored); same filter as 04_fig5_rerun.py."""
    rna = pd.read_csv(RNA_BASE / "GTEx_exp_42.txt", sep="\t", header=None, index_col=0)
    ctype = pd.read_csv(RNA_BASE / "GTEx_atac42.txt", sep="\t", header=None)[0].str.split("_", expand=True)[0].tolist()
    tf_names = set(pd.read_csv(RNA_BASE / "TFs_col2_688TFs.txt", sep="\t", header=None)[0].dropna().astype(str))
    rna.columns = ctype
    rna = np.log2(rna + 1)
    rna = rna.loc[(rna.var(1) > 1.04) & rna.index.astype(str).isin(tf_names)]
    rt = rna.T.copy()
    rt["tissue"] = [CTYPE_TO_TISSUE.get(c, c) for c in ctype]
    rna_mean = rt.groupby("tissue", sort=False).mean().T
    rna_z = rna_mean.sub(rna_mean.mean(1), axis=0).div(rna_mean.std(1).replace(0, np.nan), axis=0)
    return rna_mean, rna_z


def norm(d):
    d = d.copy()
    d["chr"] = d["chr"].astype(str).str.replace(r"^chr", "", regex=True, case=False).str.replace(r"\.0$", "", regex=True)
    for c in ["start", "end"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["ref"], d["alt"] = d["ref"].astype(str), d["alt"].astype(str)
    return d


def corr_rows(X, Y):
    """verbatim from 04_fig5_rerun.py"""
    mask = np.isfinite(X) & np.isfinite(Y)
    n = mask.sum(1)
    xx, yy = np.where(mask, X, 0.0), np.where(mask, Y, 0.0)
    mx, my = xx.sum(1) / np.maximum(n, 1), yy.sum(1) / np.maximum(n, 1)
    dx, dy = np.where(mask, X - mx[:, None], 0.0), np.where(mask, Y - my[:, None], 0.0)
    den = np.sqrt((dx * dx).sum(1) * (dy * dy).sum(1))
    good = (n >= MIN_TISSUES) & (den > 0)
    r = np.full(len(Y), np.nan)
    r[good] = (dx[good] * dy[good]).sum(1) / den[good]
    r = np.clip(r, -1, 1)
    p = np.full(len(Y), np.nan)
    f = good & (np.abs(r) < 1)
    df = n[f] - 2
    p[f] = 2 * t_dist.sf(np.abs(r[f]) * np.sqrt(df / (1 - r[f] ** 2)), df)
    p[good & (np.abs(r) == 1)] = 0.0
    return r, p


def spearman_rows(x, Y, Yr, valid):
    """verbatim from 04_fig5_rerun.py"""
    vf = valid.astype(float)
    less = (x[:, None] < x[None, :]).astype(float); eq = (x[:, None] == x[None, :]).astype(float)
    Xr = np.where(valid, vf @ less + (vf @ eq + 1) / 2, np.nan)
    return corr_rows(Xr, Yr)


def ks_small_p(p):
    p = np.sort(np.asarray(p, float))
    return np.max(np.arange(1, len(p) + 1) / len(p) - p)


def bh(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    q = p[ok]; o = np.argsort(q)
    r = q[o] * len(q) / np.arange(1, len(q) + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty_like(q); qq[o] = np.clip(r, 0, 1); out[ok] = qq
    return out


def load_core():
    """cache from S00: Y (n x tissues, float64), mapped (int16 index into TFS, -1 none), keys, tissues, TFS."""
    z = np.load(CACHE / "core_meta.npz", allow_pickle=True)
    Y = np.load(CACHE / "Y_beta23.npy", mmap_mode="r")
    return np.asarray(Y), z["mapped"], z["keys"], list(z["tissues"]), list(z["TFS"])


def pattern_groups(valid):
    """group rows by their missingness pattern -> list of (cols bool, row idx)."""
    packed = np.packbits(valid, axis=1)
    _, inv = np.unique(packed, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable"); bounds = np.flatnonzero(np.diff(inv[order])) + 1
    out = []
    for idx in np.split(order, bounds):
        out.append((valid[idx[0]].copy(), idx))
    return out


def partial_spearman(Y, X, C=None, groups=None, min_n=MIN_TISSUES, rows=None):
    """Spearman (C None) or partial Spearman of each row of Y (n x T) with each row of X (m x T), controlling the
    rank-transformed covariates C (k x T). Ranks are taken within each row's valid tissues (pattern groups).
    Returns rho, p as float32 (n x m). With C None this equals spearman_rows/corr_rows of 04_fig5_rerun.py."""
    n, T = Y.shape; m = X.shape[0]; k = 0 if C is None else C.shape[0]
    rho = np.full((n, m), np.nan, np.float32); pv = np.full((n, m), np.nan, np.float32)
    if groups is None:
        groups = pattern_groups(np.isfinite(Y))
    for cols, idx in groups:
        nv = int(cols.sum()); df = nv - 2 - k
        if nv < max(min_n, k + 3) or df < 1:
            continue
        ry = rankdata(Y[np.ix_(idx, np.flatnonzero(cols))], axis=1)
        rx = rankdata(X[:, cols], axis=1)
        D = np.ones((nv, 1))
        if k:
            D = np.column_stack([D, rankdata(C[:, cols], axis=1).T])
        Q, _ = np.linalg.qr(D)
        ey = ry - (ry @ Q) @ Q.T; ex = rx - (rx @ Q) @ Q.T
        ny = np.sqrt((ey * ey).sum(1)); nx = np.sqrt((ex * ex).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (ey / ny[:, None]) @ (ex / nx[:, None]).T
        r[~np.isfinite(r)] = np.nan
        r[(ny < 1e-9)[:, None] | (nx < 1e-9)[None, :]] = np.nan
        r = np.clip(r, -1, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            tt = np.abs(r) * np.sqrt(df / (1 - r ** 2))
        p = 2 * t_dist.sf(tt, df)
        p[np.abs(r) >= 1 - 1e-12] = 0.0
        rho[idx] = r; pv[idx] = p
    return rho, pv


def ks_perm_table(P, mapped, TFS, tf_idx, rng, n_perm=N_PERM, min_eqtl=MIN_EQTL, label=""):
    """Original per-TF test on a p-value matrix P (n x len(TFS) columns aligned to TFS):
    obs = p of SNPs mapped to the TF; pool = p of all other SNPs (same TF column); one-sided KS max(ECDF - p);
    null = n_perm random draws of the same size from the pool; empirical P; BH over TFs with >= min_eqtl SNPs."""
    rows = []
    for t in tf_idx:
        p = P[:, t]
        ok = np.isfinite(p) & (p > 0) & (p <= 1)
        o = p[ok & (mapped == t)].astype(np.float32); pl = p[ok & (mapped != t)].astype(np.float32)
        if len(o) < min_eqtl:
            continue
        ob = ks_small_p(o)
        perm = np.array([ks_small_p(rng.choice(pl, size=len(o), replace=False)) for _ in range(n_perm)])
        rows.append({"TF": TFS[t], "n_eqtls": len(o), "observed_KS": ob, "perm_mean_KS": perm.mean(),
                     "perm_median_KS": np.median(perm), "perm_q025": np.quantile(perm, .025),
                     "perm_q975": np.quantile(perm, .975), "delta_KS": ob - np.median(perm),
                     "empirical_p": (1 + np.sum(perm >= ob)) / (n_perm + 1)})
        print(f"{label} {TFS[t]} n={len(o)} KS={ob:.4f} P={rows[-1]['empirical_p']:.3g}", flush=True)
    s = pd.DataFrame(rows)
    s["FDR_BH"] = bh(s.empirical_p.to_numpy())
    return s


def orig_29():
    o = pd.read_csv(ORIG_TABLE, sep="\t")
    return o, set(o.loc[o.FDR_BH < .05, "TF"])


def html_table(df, glossary, fmt=None, max_rows=None):
    """HTML table + small column-glossary table underneath (ASCII-safe)."""
    d = df if max_rows is None else df.head(max_rows)
    h = d.to_html(index=False, float_format=fmt or (lambda v: f"{v:.3g}"), border=0, classes="t")
    g = "".join(f"<tr><td><code>{k}</code></td><td>{v}</td></tr>" for k, v in glossary.items())
    return h + f'<table class="g"><tr><th>column</th><th>meaning</th></tr>{g}</table>'


def ascii_html(s):
    return s.encode("ascii", "xmlcharrefreplace").decode("ascii")
