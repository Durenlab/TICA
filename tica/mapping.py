"""TF mapping score and variant-to-TF assignment.

Methods, "TF mapping score and variant-to-TF assignment".

For a variant *v* and a TF *i*, the binding-score change is the
alternative-minus-reference difference in motif counts inside the RE that
contains the variant,

    D[i, v] = M_alt[i, v] - M_ref[i, v],

and the mapping score multiplies its magnitude by the TF's ablation score,

    s[i, v] = |D[i, v]| * S_i.

The mapping score is not the variant's predicted effect on accessibility: dO
answers "how much does this allele change openness", s answers "through which
TF".  A variant is assigned to the TF with the highest mapping score, as long
as the score is positive and only one TF attains the maximum; otherwise it is
left unassigned.

When a variant falls in several REs, the binding change kept for each TF is
the one with the largest absolute value, and duplicate RE-variant records are
averaged first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# A tie is called when the runner-up is within this relative distance of the
# best score, which guards against ties lost to floating-point noise.
REL_TOL = 1e-9


def ablation_weights(
    ablation_table: pd.DataFrame, tf_order, tissue: str = "sum"
) -> np.ndarray:
    """The S_i weights, in the TF order of the binding-change matrix.

    Parameters
    ----------
    ablation_table : TF x tissue impacts from :mod:`tica.ablation`
    tf_order : the TF order used by the binding-change matrix
    tissue : ``"sum"`` for the summed score used in the manuscript, or a
        single tissue name.  Only the summed score is used in the paper; the
        per-tissue option is exploratory.

    Notes
    -----
    S_i sums the **absolute** per-tissue impacts.  Impacts are taken in
    absolute value here, so a signed TF x tissue table may be passed without
    the per-tissue signs cancelling — which would otherwise give near-zero or
    negative weights and leave most variants unassigned.
    """
    missing = set(tf_order) - set(ablation_table.index)
    if missing:
        raise ValueError(f"{len(missing)} TFs missing from the ablation table")
    table = ablation_table.abs()
    w = table.sum(axis=1) if tissue == "sum" else table[tissue]
    return w.reindex(tf_order).to_numpy(float)


def collapse_variant_records(
    delta: pd.DataFrame, re_cols, tf_cols, snp_col: str = "SNP"
) -> tuple[np.ndarray, np.ndarray]:
    """One signed binding-change row per variant.

    Duplicate (RE, variant) records are averaged; across REs the change with
    the largest absolute value is kept, per TF.

    Returns
    -------
    (variant ids, signed change matrix of shape (n_variant, n_tf))
    """
    grouped = delta.groupby(list(re_cols) + [snp_col], sort=False)[list(tf_cols)].mean()
    grouped = grouped.reset_index(level=list(re_cols), drop=True)
    gmax = grouped.groupby(level=0, sort=True).max()
    gmin = grouped.groupby(level=0, sort=True).min()
    keep_min = np.abs(gmin.to_numpy()) > np.abs(gmax.to_numpy())
    signed = np.where(keep_min, gmin.to_numpy(), gmax.to_numpy())
    return gmax.index.to_numpy(), signed.astype(np.float32)


def mapping_score(signed_delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """s[i, v] = |D[i, v]| * S_i, as a (n_variant, n_tf) matrix."""
    return np.abs(signed_delta) * weights[None, :]


def assign_tf(
    variants: np.ndarray,
    signed_delta: np.ndarray,
    weights: np.ndarray,
    tf_names,
    tag: str = "tica",
) -> pd.DataFrame:
    """Assign each variant to the TF with the highest mapping score.

    Returns a table with, per variant, the assigned TF (``None`` when the
    score is zero or the maximum is tied), the winning score, the signed
    binding change of the winning TF, how many TFs tied, and the ratio of the
    best to the runner-up score — a confidence measure, not a filter used in
    the manuscript.
    """
    tf_names = np.asarray(tf_names)
    scores = mapping_score(signed_delta, weights)
    best = scores.argmax(axis=1)
    rows = np.arange(len(scores))
    top = scores[rows, best]

    n_tied = (scores >= top[:, None] * (1 - REL_TOL)).sum(axis=1)
    assigned = (top > 0) & (n_tied == 1)

    runner_up = np.partition(scores, -2, axis=1)[:, -2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(runner_up > 0, top / runner_up, np.inf)

    return pd.DataFrame(
        {
            "SNP": variants,
            f"TF_{tag}": np.where(assigned, tf_names[best], None),
            f"score_{tag}": np.where(assigned, top, np.nan),
            f"delta_{tag}": np.where(assigned, signed_delta[rows, best], np.nan),
            f"n_tied_{tag}": np.where(top > 0, n_tied, 0),
            f"top1_over_top2_{tag}": np.where(assigned, ratio, np.nan),
        }
    )
