"""Part 2: replace the 1.75xIQR Fisher-OR outlier removal with a TF-family filter.

Same-family TF pairs (shared DNA-binding domain family, Lambert et al. 2018
Human TFs DBD; TFClass family from JASPAR 2024 as a sensitivity check) are
removed instead of IQR outliers, and the two ChIP figures are re-run:

  * Pair model   (plot_ChIP_pair_model_two_sided.ipynb):
        two-sided MWU at top 10% |beta| + one-sided depletion across cutoffs
  * Triple model (plot_ChIP_tri_model_pair_diff_cutoff_clean.ipynb):
        one-sided enrichment across cutoffs + s2.plot_top_beta_vs_rest at 10%

Test code is copied from those notebooks so only the filter differs.
Nothing outside this folder is written.

Run from the analysis folder:
  python scripts/02_family_filter_rerun.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SECTION2 = ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SECTION2))
import chip_outlier_lib as L
import section2_functions as s2

RES = ROOT / "results"
PDF = ROOT / "PDFs"
MAPPING_PKL = SECTION2 / "coef_mapping_results.pkl"

PAIR_CUTOFFS = [0.5, 1, 2, 3, 5, 10, 15]                                   # percent
TRI_CUTOFFS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)       # fraction
PRIMARY = "family_lambert_dbd"


def build_filters():
    fam = pd.read_csv(RES / "tf190_family_annotation.tsv", sep="\t", index_col="TF")
    ann = pd.read_csv(RES / "01_all_chip_pairs_annotated.tsv", sep="\t")
    confined = {frozenset(p) for p in
                ann.loc[ann["confined_shared_biosample"], ["TF1", "TF2"]].itertuples(index=False)}

    def no_removal(df):
        out = L.log_positive(df)
        out["fisher_odr"] = out.pop("log_odr")
        return out

    def family_and_cell_line(df):
        out = L.log_and_remove_same_family(df, fam, "lambert_dbd", verbose=False)
        keep = [frozenset(p) not in confined for p in zip(out["TF1"], out["TF2"])]
        return out.loc[keep].copy()

    def family_and_no_hmga1(df):
        # HMGA1 (AT-hook, one IMR-90 ChIP) accounts for 100/102 low-tail outliers
        out = L.log_and_remove_same_family(df, fam, "lambert_dbd", verbose=False)
        return out.loc[(out["TF1"] != "HMGA1") & (out["TF2"] != "HMGA1")].copy()

    return {
        "iqr1.75_original": s2.log_and_remove_fisher_outliers,
        "family_lambert_dbd": lambda d: L.log_and_remove_same_family(d, fam, "lambert_dbd"),
        "family_tfclass": lambda d: L.log_and_remove_same_family(d, fam, "tfclass_family"),
        "no_outlier_removal": no_removal,
        "family_lambert_dbd+drop_cell_line_confined": family_and_cell_line,
        "family_lambert_dbd+drop_HMGA1": family_and_no_hmga1,
    }, fam


# ------------------------------------------------------------------
# Tests copied from plot_ChIP_pair_model_two_sided.ipynb
# ------------------------------------------------------------------
def pair_model_tests(pair_df):
    dat = pair_df.copy()
    dat["beta"] = pd.to_numeric(dat["beta"], errors="coerce")
    dat["fisher_odr"] = pd.to_numeric(dat["fisher_odr"], errors="coerce")
    dat["abs_beta"] = dat["beta"].abs()
    dat = (dat.dropna(subset=["abs_beta", "fisher_odr"])
              .sort_values("abs_beta", ascending=False)
              .reset_index(drop=True))
    rows = []
    for pct in PAIR_CUTOFFS:
        n_top = max(1, int(np.ceil(len(dat) * pct / 100)))
        top = dat.iloc[:n_top]["fisher_odr"].to_numpy()
        rest = dat.iloc[n_top:]["fisher_odr"].to_numpy()
        _, p_less = stats.mannwhitneyu(top, rest, alternative="less")
        _, p_two = stats.mannwhitneyu(top, rest, alternative="two-sided")
        rows.append({
            "top_percent": pct, "n_top": n_top, "n_rest": len(rest),
            "median_top": np.median(top), "median_rest": np.median(rest),
            "median_ratio": np.median(top) / np.median(rest),
            "p_depletion": p_less, "p_two_sided": p_two,
        })
    res = pd.DataFrame(rows)
    res["p_depletion_bonferroni"] = np.minimum(res["p_depletion"] * len(res), 1.0)
    return res


def plot_pair_two_sided(pair_df, top_frac, title, out_pdf):
    """Same layout as plot_top_beta_vs_rest in plot_ChIP_pair_model_two_sided.ipynb."""
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                         "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    dat = pair_df.copy()
    dat["abs_beta"] = pd.to_numeric(dat["beta"], errors="coerce").abs()
    dat = (dat.dropna(subset=["abs_beta", "fisher_odr"])
              .sort_values("abs_beta", ascending=False).reset_index(drop=True))
    n_top = max(1, int(np.ceil(len(dat) * top_frac)))
    top = dat.iloc[:n_top]["fisher_odr"].to_numpy(float)
    other = dat.iloc[n_top:]["fisher_odr"].to_numpy(float)
    pval = stats.mannwhitneyu(top, other, alternative="two-sided").pvalue

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    data = [top, other]
    parts = ax.violinplot(data, positions=[0, 1], widths=0.8, showmeans=False,
                          showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_alpha(0.25)
    ax.boxplot(data, positions=[0, 1], widths=0.25, showfliers=False,
               medianprops=dict(linewidth=2), whiskerprops=dict(linewidth=1.5),
               capprops=dict(linewidth=1.5), boxprops=dict(linewidth=1.5))
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        ax.scatter(rng.normal(i, 0.05, size=len(vals)), vals, s=10, alpha=0.18, edgecolors="none")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"top {top_frac * 100:.2f}%", "other"])
    ax.set_ylabel("log(Fisher OR)")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.5, 0.97, f"two-sided $P$ = {pval:.2e}", transform=ax.transAxes,
            ha="center", va="top", fontsize=14)
    ax.text(0.98, 0.03, f"n_top={len(top)}\nn_other={len(other)}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=12,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8))
    plt.tight_layout()
    fig.savefig(out_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pval


# ------------------------------------------------------------------
# Tests copied from plot_ChIP_tri_model_pair_diff_cutoff_clean.ipynb
# ------------------------------------------------------------------
def test_top_beta_cutoffs(df, cutoffs=TRI_CUTOFFS, beta_col="beta", fisher_col="fisher_odr"):
    dat = df[[beta_col, fisher_col]].copy()
    dat[beta_col] = pd.to_numeric(dat[beta_col], errors="coerce")
    dat[fisher_col] = pd.to_numeric(dat[fisher_col], errors="coerce")
    dat["abs_beta"] = dat[beta_col].abs()
    dat = (dat.dropna(subset=["abs_beta", fisher_col])
              .sort_values("abs_beta", ascending=False).reset_index(drop=True))
    rows = []
    for frac in cutoffs:
        n_top = max(1, int(np.ceil(len(dat) * frac)))
        top = dat.iloc[:n_top][fisher_col].to_numpy(float)
        rest = dat.iloc[n_top:][fisher_col].to_numpy(float)
        p = stats.mannwhitneyu(top, rest, alternative="greater").pvalue
        med_top, med_rest = np.median(top), np.median(rest)
        rows.append({
            "top_percent": 100 * frac, "n_top": n_top, "n_rest": len(rest),
            "median_top": med_top, "median_rest": med_rest,
            "median_difference": med_top - med_rest,
            "median_ratio": med_top / med_rest if med_rest != 0 else np.nan,
            "p_value": p,
        })
    return pd.DataFrame(rows)


def plot_cutoff_significance(results, out_pdf, title="ChIP-seq enrichment across |β| cutoffs"):
    x = results["top_percent"].to_numpy(float)
    p = results["p_value"].to_numpy(float)
    y = -np.log10(np.clip(p, np.finfo(float).tiny, 1.0))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(x, y, marker="o", linewidth=1.8, markersize=6)
    ax.axhline(-np.log10(0.05), linestyle="--", linewidth=1, color="0.4")
    for xi, yi, pi in zip(x, y, p):
        label = "***" if pi < 0.001 else "**" if pi < 0.01 else "*" if pi < 0.05 else "ns"
        ax.text(xi, yi, label, ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Top Pair terms by |β| (%)")
    ax.set_ylabel(r"$-\log_{10}(P)$")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_variant_comparison(pair_all, tri_all, out_pdf):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for v, g in pair_all.groupby("filter", sort=False):
        axes[0].plot(g["top_percent"], -np.log10(g["p_depletion"]), marker="o", label=v)
    for v, g in tri_all.groupby("filter", sort=False):
        axes[1].plot(g["top_percent"], -np.log10(g["p_value"]), marker="o", label=v)
    axes[0].set_title("Pair model: ChIP depletion (one-sided)")
    axes[1].set_title("Triple model pair terms: ChIP enrichment (one-sided)")
    for ax in axes:
        ax.axhline(-np.log10(0.05), ls="--", lw=1, c="0.4")
        ax.set_xlabel("Top terms by |β| (%)")
        ax.set_ylabel(r"$-\log_{10}(P)$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    with open(MAPPING_PKL, "rb") as f:
        dfs = pickle.load(f)
    pair_raw = dfs["mapped_pair_pair_model"].copy()
    tri_raw = dfs["mapped_pair_from_tri_model"].copy()
    filters, fam = build_filters()

    pair_all, tri_all, counts = [], [], []
    for name, fn in filters.items():
        print(f"\n===== {name} =====")
        pair_df = fn(pair_raw)
        pair_df["abs_beta"] = pair_df["beta"].abs()
        tri_df = fn(tri_raw)

        pr = pair_model_tests(pair_df)
        pr.insert(0, "filter", name)
        tr = test_top_beta_cutoffs(tri_df)
        tr.insert(0, "filter", name)
        pair_all.append(pr)
        tri_all.append(tr)
        counts.append({"filter": name, "n_pairs_kept": len(pair_df),
                       "n_pairs_removed_after_log": 5670 - len(pair_df)})

        slug = name.replace("+", "_plus_").replace(".", "p")
        pair_df.to_csv(RES / f"02_filtered_pairs_pair_model_{slug}.tsv", sep="\t", index=False)
        tri_df.to_csv(RES / f"02_filtered_pairs_triple_model_{slug}.tsv", sep="\t", index=False)

        if name in (PRIMARY, "iqr1.75_original"):
            plot_pair_two_sided(pair_df, 0.10, f"Pair model ChIP Fisher OR, top 10% |β| ({name})",
                                PDF / f"pair_model_ChIP_two_sided_top_10_{slug}.pdf")
            plot_cutoff_significance(tr, PDF / f"triple_model_pair_cutoff_significance_{slug}.pdf",
                                     title=f"ChIP-seq enrichment ({name})")
            s2.plot_top_beta_vs_rest(
                tri_df, beta_col="beta", fisher_col="fisher_odr", top_frac=0.10,
                title=f"Triple model: ChIP-seq Fisher OR by |beta| ({name})",
                out_pdf=PDF / f"triple_model_pair_top_10_{slug}.pdf")
            plt.close("all")

    pair_all = pd.concat(pair_all, ignore_index=True)
    tri_all = pd.concat(tri_all, ignore_index=True)
    pair_all.to_csv(RES / "02_pair_model_chip_depletion_by_filter.tsv", sep="\t", index=False)
    tri_all.to_csv(RES / "02_triple_model_chip_enrichment_by_filter.tsv", sep="\t", index=False)
    pd.DataFrame(counts).to_csv(RES / "02_pairs_kept_by_filter.tsv", sep="\t", index=False)
    plot_variant_comparison(pair_all, tri_all, PDF / "02_filter_comparison_pvalues.pdf")

    # Pairs removed by the primary family filter, for review
    ann = L.annotate_family(L.log_positive(pair_raw), fam, levels=("lambert_dbd", "tfclass_family"))
    removed = ann[ann["same_lambert_dbd"]].sort_values("log_odr", ascending=False)
    removed[["TF1", "TF2", "fisher_odr", "log_odr", "lambert_dbd_1", "lambert_dbd_2",
             "tfclass_family_1", "tfclass_family_2", "beta"]].rename(
        columns={"beta": "beta_pair_model"}).to_csv(
        RES / "02_same_family_pairs_removed_lambert_dbd.tsv", sep="\t", index=False)

    pd.set_option("display.width", 220)
    print("\nPairs kept:\n", pd.DataFrame(counts).to_string(index=False))
    print("\nPair model (depletion, one-sided less; two-sided also shown):")
    print(pair_all.round(4).to_string(index=False))
    print("\nTriple model pair terms (enrichment, one-sided greater):")
    print(tri_all.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
