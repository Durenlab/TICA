"""Helpers for the ChIP-seq Fisher-OR outlier audit and the TF-family filter.

The baseline filter in ``section2_functions.log_and_remove_fisher_outliers``
drops non-positive Fisher ORs, log-transforms, and removes 1.75xIQR outliers
(both tails). This module reproduces that rule so the removed pairs can be
inspected, and provides a replacement filter that removes TF pairs from the
same DNA-binding family instead.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = "${TICA_PALMETTO}/0608_tri_retrain/data"
CRM_BED = f"{DATA_DIR}/chip_crm_190TF.bed"
NONZERO_TFS = f"{DATA_DIR}/tf_pair_stats/TF_nonzero.txt"
FISHER_TSV = f"{DATA_DIR}/tf_pair_stats/TF_fisher_odds_ratio.tsv"

FAMILY_LEVELS = ("lambert_dbd", "tfclass_family")


# ------------------------------------------------------------------
# Baseline rule (same as section2_functions.log_and_remove_fisher_outliers)
# ------------------------------------------------------------------
def log_positive(df, fisher_col="fisher_odr"):
    """Keep positive Fisher ORs and add log_odr; fisher_col is left untouched."""
    out = df.copy()
    out[fisher_col] = pd.to_numeric(out[fisher_col], errors="coerce")
    out = out.loc[out[fisher_col] > 0].copy()
    out["log_odr"] = np.log(out[fisher_col])
    return out


def iqr_bounds(log_values, iqr_mult=1.75):
    q1, q3 = np.quantile(log_values, [0.25, 0.75])
    iqr = q3 - q1
    return q1 - iqr_mult * iqr, q3 + iqr_mult * iqr


def flag_iqr_outliers(df, fisher_col="fisher_odr", iqr_mult=1.75):
    """Positive-OR rows with log_odr, iqr_outlier flag and tail (low/high)."""
    out = log_positive(df, fisher_col)
    lower, upper = iqr_bounds(out["log_odr"], iqr_mult)
    out["iqr_outlier"] = ~out["log_odr"].between(lower, upper)
    out["outlier_tail"] = np.where(
        out["log_odr"] > upper, "high", np.where(out["log_odr"] < lower, "low", "")
    )
    out.attrs["iqr_bounds"] = (lower, upper)
    return out


# ------------------------------------------------------------------
# TF family annotation
# ------------------------------------------------------------------
def _clean(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    return np.nan if x in ("", "Unknown", "None", "nan") else x


def load_family_table(tfs, lambert_csv, jaspar_tsv):
    """Per-TF family table from Lambert 2018 (DBD) and JASPAR 2024 (TFClass).

    Missing/unknown annotations are NaN and never count as a family match.
    """
    lam = pd.read_csv(lambert_csv)
    lam = lam.drop_duplicates("HGNC symbol").set_index("HGNC symbol")

    jas = pd.read_csv(jaspar_tsv, sep="\t")
    jas["TF"] = jas["TF"].str.upper()

    def most_common(s):
        s = [v for v in s.dropna() if v != ""]
        return Counter(s).most_common(1)[0][0] if s else np.nan

    jas_fam = jas.groupby("TF")["tf_family"].agg(most_common)
    jas_cls = jas.groupby("TF")["tf_class"].agg(most_common)

    rows = []
    for tf in tfs:
        rows.append({
            "TF": tf,
            "lambert_dbd": _clean(lam["DBD"].get(tf)),
            "lambert_is_tf": lam["Is TF?"].get(tf, np.nan),
            "tfclass_family": _clean(jas_fam.get(tf.upper())),
            "tfclass_class": _clean(jas_cls.get(tf.upper())),
        })
    return pd.DataFrame(rows).set_index("TF")


def _family_sets(value):
    """Multi-family strings (e.g. 'Homeodomain; POU' or 'A;B') -> set."""
    if pd.isna(value):
        return set()
    return {v.strip() for v in str(value).replace(";", ",").split(",") if v.strip()}


def same_family(fam1, fam2):
    s1, s2 = _family_sets(fam1), _family_sets(fam2)
    return bool(s1 & s2)


def annotate_family(df, fam_table, levels=FAMILY_LEVELS):
    out = df.copy()
    for level in levels:
        f1 = out["TF1"].map(fam_table[level])
        f2 = out["TF2"].map(fam_table[level])
        out[f"{level}_1"] = f1
        out[f"{level}_2"] = f2
        out[f"same_{level}"] = [same_family(a, b) for a, b in zip(f1, f2)]
    return out


def log_and_remove_same_family(df, fam_table, level="lambert_dbd",
                               fisher_col="fisher_odr", verbose=True):
    """Drop-in replacement for s2.log_and_remove_fisher_outliers.

    Keeps positive ORs, log-transforms fisher_col in place (as the baseline
    does), and removes TF pairs from the same family instead of IQR outliers.
    """
    out = df.copy()
    out[fisher_col] = pd.to_numeric(out[fisher_col], errors="coerce")
    valid = out[fisher_col] > 0
    n_invalid = int((~valid).sum())
    out = out.loc[valid].copy()
    out[fisher_col] = np.log(out[fisher_col])

    fam = annotate_family(out, fam_table, levels=(level,))
    keep = ~fam[f"same_{level}"]
    n_same = int((~keep).sum())
    out = out.loc[keep.to_numpy()].copy()

    if verbose:
        print(f"{fisher_col}:")
        print(f"  Removed {n_invalid} non-positive values before log transform.")
        print(f"  Removed {n_same} same-family pairs ({level}).")
        print(f"  Remaining rows: {len(out)}")
    return out


# ------------------------------------------------------------------
# ChIP CRM contingency / HOT-region diagnostics
# ------------------------------------------------------------------
def crm_pair_stats(crm_bed=CRM_BED, nonzero_tfs=NONZERO_TFS, hot_quantile=0.99):
    """Recompute the Fisher 2x2 counts behind TF_fisher_odds_ratio.tsv.

    Returns (per_tf, per_pair):
      per_tf  : n_crm per TF, plus the HOT threshold used
      per_pair: a (co-bound), b, c, d, sample OR, Woolf SE of log OR,
                and the fraction of co-bound CRMs that are HOT
                (CRM TF count >= hot_quantile over all CRMs, all ReMap TFs).
    """
    tfs = [l.strip() for l in open(nonzero_tfs) if l.strip()]
    idx = {t: i for i, t in enumerate(tfs)}

    rows, cols, crm_size = [], [], []
    n_crm = 0
    with open(crm_bed) as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            names = fields[3].split(",") if len(fields) > 3 else []
            crm_size.append(len(set(names)))
            for t in set(names):
                j = idx.get(t)
                if j is not None:
                    rows.append(n_crm)
                    cols.append(j)
            n_crm += 1

    crm_size = np.asarray(crm_size)
    X = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(n_crm, len(tfs))
    )
    hot_thr = np.quantile(crm_size, hot_quantile)
    hot = (crm_size >= hot_thr).astype(np.int64)

    co = (X.T @ X).toarray()
    co_hot = (X.T @ sparse.diags(hot) @ X).toarray()
    tf_n = np.diag(co).copy()

    i1, i2 = np.triu_indices(len(tfs), k=1)
    a = co[i1, i2]
    b = tf_n[i1] - a
    c = tf_n[i2] - a
    d = n_crm - tf_n[i1] - tf_n[i2] + a
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = (a * d) / (b * c)
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        hot_frac = co_hot[i1, i2] / a

    per_pair = pd.DataFrame({
        "TF_a": np.asarray(tfs)[i1], "TF_b": np.asarray(tfs)[i2],
        "n_cobound": a, "n_a_only": b, "n_b_only": c, "n_neither": d,
        "or_recomputed": odds, "se_log_or": se, "hot_frac_cobound": hot_frac,
    })
    per_tf = pd.DataFrame({"TF": tfs, "n_crm": tf_n}).set_index("TF")
    per_tf.attrs["n_crm_total"] = n_crm
    per_tf.attrs["hot_threshold"] = hot_thr
    per_tf.attrs["hot_frac_all"] = hot.mean()
    return per_tf, per_pair


def merge_pair_table(df, per_pair):
    """Attach per_pair columns to df regardless of TF1/TF2 order."""
    key = lambda a, b: ["|".join(sorted(x)) for x in zip(a, b)]
    pp = per_pair.copy()
    pp["pair_key"] = key(pp["TF_a"], pp["TF_b"])
    out = df.copy()
    out["pair_key"] = key(out["TF1"], out["TF2"])
    return out.merge(pp.drop(columns=["TF_a", "TF_b"]), on="pair_key", how="left")


# ------------------------------------------------------------------
# ReMap biosample diagnostics
# ------------------------------------------------------------------
def load_biosamples(tsv):
    """TF -> {biosample: n_peaks} from remap_tf_biosample_peakcounts.tsv."""
    bs = pd.read_csv(tsv, sep="\t", header=None, names=["TF", "biosample", "n_peaks"])
    return {tf: dict(zip(g["biosample"], g["n_peaks"])) for tf, g in bs.groupby("TF")}


def annotate_biosamples(df, tf_bios):
    out = df.copy()
    b1 = out["TF1"].map(lambda t: set(tf_bios.get(t, {})))
    b2 = out["TF2"].map(lambda t: set(tf_bios.get(t, {})))
    out["n_biosample_1"] = b1.map(len)
    out["n_biosample_2"] = b2.map(len)
    out["shared_biosamples"] = [",".join(sorted(x & y)) for x, y in zip(b1, b2)]
    out["n_shared_biosamples"] = [len(x & y) for x, y in zip(b1, b2)]
    out["jaccard_biosample"] = [
        len(x & y) / len(x | y) if (x | y) else np.nan for x, y in zip(b1, b2)
    ]
    # Every peak of at least one TF comes from a cell line the other TF was
    # also profiled in, and that TF has <=2 biosamples: co-occurrence is then
    # measured within one cell type's accessible chromatin.
    out["confined_shared_biosample"] = [
        bool(x & y) and (x <= y or y <= x) and min(len(x), len(y)) <= 2
        for x, y in zip(b1, b2)
    ]
    return out
