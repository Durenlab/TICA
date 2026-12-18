"""Part 1: are the 1.75xIQR Fisher-OR outliers technical artifacts or biology?

Reproduces the outliers removed by s2.log_and_remove_fisher_outliers and
annotates every ChIP-covered TF pair with
  * technical features: CRM counts, contingency cell sizes, SE of log OR,
    HOT-region share of co-bound CRMs, ReMap biosample overlap;
  * biological features: same TF family (Lambert 2018 DBD / TFClass family),
    PPI distance, expression correlation, model |beta|.
Outliers are then compared with the remaining pairs.

Run from the analysis folder:
  python scripts/01_audit_iqr_outliers.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import chip_outlier_lib as L

RES = ROOT / "results"
PDF = ROOT / "PDFs"
EXT = ROOT / "external_data"
MAPPING_PKL = ROOT.parent / "coef_mapping_results.pkl"
TF190 = "${TICA_PALMETTO}/0608_tri_retrain/rna_190_ls.txt"


def build_annotated_pairs():
    with open(MAPPING_PKL, "rb") as f:
        dfs = pickle.load(f)
    pair = dfs["mapped_pair_pair_model"][["TF1", "TF2", "fisher_odr", "ppi_dist", "corr", "beta"]]
    pair = pair.rename(columns={"beta": "beta_pair_model"})
    tri = dfs["mapped_pair_from_tri_model"][["TF1", "TF2", "beta"]].rename(
        columns={"beta": "beta_triple_model"})
    pair = pair.merge(tri, on=["TF1", "TF2"], how="left")

    flagged = L.flag_iqr_outliers(pair, iqr_mult=1.75)
    lower, upper = flagged.attrs["iqr_bounds"]

    tfs = [l.strip() for l in open(TF190) if l.strip()]
    fam = L.load_family_table(
        tfs,
        EXT / "HumanTFs_Lambert2018_DatabaseExtract_v1.01.csv",
        EXT / "JASPAR2024_CORE_vertebrates_tfclass.tsv",
    )
    fam.to_csv(RES / "tf190_family_annotation.tsv", sep="\t")

    per_tf, per_pair = L.crm_pair_stats()
    per_tf.to_csv(RES / "chip_tf_crm_counts.tsv", sep="\t")

    tf_bios = L.load_biosamples(RES / "remap_tf_biosample_peakcounts.tsv")

    out = L.annotate_family(flagged, fam)
    out = L.merge_pair_table(out, per_pair)
    out = L.annotate_biosamples(out, tf_bios)
    out["n_crm_1"] = out["TF1"].map(per_tf["n_crm"])
    out["n_crm_2"] = out["TF2"].map(per_tf["n_crm"])
    out["min_n_crm"] = out[["n_crm_1", "n_crm_2"]].min(axis=1)
    out["ppi_direct"] = out["ppi_dist"] == 1
    out["abs_corr"] = out["corr"].abs()
    out["abs_beta_pair_model"] = out["beta_pair_model"].abs()
    out["abs_beta_triple_model"] = out["beta_triple_model"].abs()
    out["biosamples_1"] = out["TF1"].map(lambda t: ",".join(sorted(tf_bios.get(t, {}))))
    out["biosamples_2"] = out["TF2"].map(lambda t: ",".join(sorted(tf_bios.get(t, {}))))
    return out, (lower, upper), per_tf


def classify(row):
    """Transparent per-pair call; flags are listed so the call can be audited."""
    tech, bio = [], []
    if row["confined_shared_biosample"]:
        tech.append("same_single_cell_line")
    if row["min_n_crm"] < 5000:
        tech.append("low_ChIP_depth(<5k CRMs)")
    if row["se_log_or"] > 0.25:
        tech.append("unstable_logOR(SE>0.25)")
    if row["hot_frac_cobound"] > 0.5:
        tech.append("HOT_region_driven")
    if row["same_lambert_dbd"] or row["same_tfclass_family"]:
        bio.append("same_family")
    if row["ppi_direct"]:
        bio.append("direct_PPI")
    if row["n_shared_biosamples"] == 0:
        bio.append("no_shared_cell_line")
    if row["outlier_tail"] == "low":
        call = "low_tail(no_co-binding_signal)"
    elif tech and not bio:
        call = "likely_artifact"
    elif tech and bio:
        call = "ambiguous"
    elif bio:
        call = "likely_biological"
    else:
        call = "unexplained"
    return pd.Series({"technical_flags": ";".join(tech),
                      "biological_flags": ";".join(bio), "call": call})


def compare_groups(df, group_col, features_bool, features_num):
    rows = []
    g1 = df[df[group_col]]
    g0 = df[~df[group_col]]
    for f in features_bool:
        a, b = int(g1[f].sum()), int(g0[f].sum())
        table = [[a, len(g1) - a], [b, len(g0) - b]]
        orr, p = stats.fisher_exact(table)
        rows.append({"feature": f, "type": "fraction", "outlier": a / len(g1),
                     "rest": b / len(g0), "effect(OR)": orr, "p": p,
                     "test": "Fisher exact (two-sided)"})
    for f in features_num:
        x, y = g1[f].dropna(), g0[f].dropna()
        p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
        rows.append({"feature": f, "type": "median", "outlier": x.median(),
                     "rest": y.median(), "effect(OR)": np.nan, "p": p,
                     "test": "Mann-Whitney U (two-sided)"})
    return pd.DataFrame(rows)


def main():
    RES.mkdir(exist_ok=True)
    PDF.mkdir(exist_ok=True)
    df, (lower, upper), per_tf = build_annotated_pairs()

    print(f"Positive-OR ChIP pairs: {len(df)}")
    print(f"log(OR) 1.75xIQR bounds: [{lower:.3f}, {upper:.3f}]")
    print(df["outlier_tail"].replace("", "kept").value_counts().to_string())

    df = pd.concat([df, df.apply(classify, axis=1)], axis=1)
    df.drop(columns="pair_key").to_csv(RES / "01_all_chip_pairs_annotated.tsv", sep="\t", index=False)

    keep_cols = [
        "TF1", "TF2", "fisher_odr", "log_odr", "outlier_tail", "call",
        "technical_flags", "biological_flags",
        "n_cobound", "n_crm_1", "n_crm_2", "se_log_or", "hot_frac_cobound",
        "biosamples_1", "biosamples_2", "shared_biosamples", "confined_shared_biosample",
        "lambert_dbd_1", "lambert_dbd_2", "same_lambert_dbd",
        "tfclass_family_1", "tfclass_family_2", "same_tfclass_family",
        "ppi_dist", "corr", "beta_pair_model", "beta_triple_model",
    ]
    outl = df[df["iqr_outlier"]].sort_values("log_odr", ascending=False)[keep_cols]
    outl.to_csv(RES / "01_iqr_outliers_annotated.tsv", sep="\t", index=False)

    # --- outliers vs rest -------------------------------------------------
    df["is_high_outlier"] = df["outlier_tail"] == "high"
    df["is_low_outlier"] = df["outlier_tail"] == "low"
    df["same_family_any"] = df["same_lambert_dbd"] | df["same_tfclass_family"]
    df["low_depth"] = df["min_n_crm"] < 5000
    df["single_cell_line_both"] = (df["n_biosample_1"] == 1) & (df["n_biosample_2"] == 1)
    bool_f = ["confined_shared_biosample", "single_cell_line_both", "low_depth",
              "same_lambert_dbd", "same_tfclass_family", "same_family_any", "ppi_direct"]
    num_f = ["min_n_crm", "n_cobound", "se_log_or", "hot_frac_cobound",
             "n_shared_biosamples", "abs_corr", "abs_beta_pair_model", "abs_beta_triple_model"]
    comp = []
    for g in ["iqr_outlier", "is_high_outlier", "is_low_outlier"]:
        c = compare_groups(df, g, bool_f, num_f)
        c.insert(0, "outlier_group", g)
        c.insert(1, "n_outlier", int(df[g].sum()))
        comp.append(c)
    comp = pd.concat(comp)
    comp.to_csv(RES / "01_outlier_vs_rest_feature_comparison.tsv", sep="\t", index=False)

    # --- multivariable model of high-tail outlier status -------------------
    X = pd.DataFrame({
        "confined_shared_biosample": df["confined_shared_biosample"].astype(float),
        "log10_min_n_crm": np.log10(df["min_n_crm"]),
        "hot_frac_cobound": df["hot_frac_cobound"].fillna(0),
        "same_family_any": df["same_family_any"].astype(float),
        "ppi_direct": df["ppi_direct"].astype(float),
        "abs_corr": df["abs_corr"].fillna(0),
    })
    fit = sm.Logit(df["is_high_outlier"].astype(float), sm.add_constant(X)).fit(disp=0)
    logit = pd.DataFrame({"coef": fit.params, "OR": np.exp(fit.params),
                          "p": fit.pvalues, "ci_low": np.exp(fit.conf_int()[0]),
                          "ci_high": np.exp(fit.conf_int()[1])})
    logit.to_csv(RES / "01_logit_high_outlier_predictors.tsv", sep="\t")

    # --- within-cell-line control -----------------------------------------
    # If the outliers are cell-line co-occurrence, then *all* pairs of TFs
    # confined to the same single cell line should have inflated ORs.
    conf = df[df["confined_shared_biosample"]]
    cl = (conf.assign(cell_line=conf["shared_biosamples"])
              .groupby("cell_line")
              .agg(n_pairs=("log_odr", "size"),
                   median_log_or=("log_odr", "median"),
                   n_high_outlier=("is_high_outlier", "sum"))
              .sort_values("n_pairs", ascending=False))
    cl.loc["(pairs not confined to a shared cell line)"] = [
        int((~df["confined_shared_biosample"]).sum()),
        df.loc[~df["confined_shared_biosample"], "log_odr"].median(),
        int(df.loc[~df["confined_shared_biosample"], "is_high_outlier"].sum()),
    ]
    cl.to_csv(RES / "01_cell_line_confined_pairs_logOR.tsv", sep="\t")

    # --- figure ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    for flag, color, lab in [(False, "#9e9e9e", "TFs from different/multiple cell lines"),
                             (True, "#d1495b", "both TFs confined to the same cell line")]:
        s = df[df["confined_shared_biosample"] == flag]
        ax.scatter(np.log10(s["min_n_crm"]), s["log_odr"], s=6, alpha=0.5, c=color,
                   edgecolors="none", label=lab)
    for y in (lower, upper):
        ax.axhline(y, ls="--", lw=1, c="k")
    ax.set_xlabel(r"$\log_{10}$ CRMs of the less-profiled TF")
    ax.set_ylabel("log(Fisher OR)")
    ax.set_title("1.75×IQR bounds (dashed)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    calls = outl["call"].value_counts()
    ax.barh(calls.index[::-1], calls.values[::-1], color="#4a6fa5")
    ax.set_xlabel("Number of removed pairs")
    ax.set_title(f"Call for the {len(outl)} removed pairs")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(PDF / "01_iqr_outlier_audit.pdf", bbox_inches="tight")

    pd.set_option("display.width", 200)
    print("\nCalls among removed pairs:\n", outl["call"].value_counts().to_string())
    print("\nFeature comparison (high-tail outliers vs rest):")
    print(comp[comp.outlier_group == "is_high_outlier"].round(4).to_string(index=False))
    print("\nLogit for high-tail outlier status:\n", logit.round(4).to_string())
    print("\nCell-line-confined pairs:\n", cl.round(3).to_string())


if __name__ == "__main__":
    main()
