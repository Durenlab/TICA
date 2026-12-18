"""Variant scoring by sequence perturbation.

Methods, "Variant scoring through sequence perturbation".

Each alternative allele is substituted into the sequence of the RE that
contains it and the RE is rescanned with HOMER, exactly as in training.  TF
expression is held fixed at the chosen tissue's profile, so only the binding
features change.  The variant score is

    dO = O_hat(alternative) - O_hat(reference),

the predicted change in openness.  Analyses rank variants by its magnitude
|dO| and use the signed value only where direction matters.

Because the model is fitted on accessibility standardized within each RE, a
prediction is returned to the openness scale by multiplying by the RE's
standard deviation.  That factor is part of the prediction, not a separate
prior: it undoes the z-scoring the model was trained under.

Indels are allowed to change sequence length; sequences are neither trimmed
nor padded.  A variant overlapping several REs is assigned to the RE with the
highest accessibility standard deviation across the 42 training samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def tissue_weights(
    coef: np.ndarray, expression_z: pd.DataFrame, tissue: str
) -> np.ndarray:
    """Per-term weight in one tissue: coefficient x standardized expression.

    Once expression is fixed, the model is linear in the binding scores, so a
    variant's effect is the weighted sum of its binding-score changes.  This
    is what makes genome-wide scoring tractable.

    Parameters
    ----------
    coef : (n_term,) fitted coefficients, in feature order
    expression_z : (n_term, n_tissue) standardized expression score, indexed
        by term and with one column per tissue context
    tissue : column of ``expression_z`` to score in

    Returns
    -------
    (n_term,) weights
    """
    if len(coef) != expression_z.shape[0]:
        raise ValueError(
            f"{len(coef)} coefficients but {expression_z.shape[0]} expression rows"
        )
    return coef * expression_z[tissue].to_numpy(float)


def delta_openness(
    binding_delta: np.ndarray, weights: np.ndarray, re_sd: np.ndarray
) -> np.ndarray:
    """dO for a block of variants.

    Parameters
    ----------
    binding_delta : (n_variant, n_term) alternative-minus-reference change in
        each term's binding score
    weights : (n_term,) output of :func:`tissue_weights`
    re_sd : (n_variant,) standard deviation of the containing RE's openness
        across the 42 training samples

    Returns
    -------
    (n_variant,) signed predicted change in openness
    """
    delta_z = binding_delta @ weights
    return delta_z * re_sd


def term_binding_delta(
    tf_delta: np.ndarray, pair_members: np.ndarray, triple_members=None
) -> np.ndarray:
    """Binding-score change of every term, from the per-TF motif-count change.

    A pair's or triple's binding score is the geometric mean of its members'
    motif counts.  The original genome-wide implementation uses the
    arithmetic mean of the members' changes as the change of a pair term,
    which is what the released score matrices were built with.

    Parameters
    ----------
    tf_delta : (n_variant, n_tf) change in motif count per TF
    pair_members : (n_pair, 2) TF indices
    triple_members : optional (n_triple, 3) TF indices

    Returns
    -------
    (n_variant, n_term) with the single, pair and triple blocks concatenated
    in feature order
    """
    blocks = [tf_delta]
    blocks.append(
        (tf_delta[:, pair_members[:, 0]] + tf_delta[:, pair_members[:, 1]]) / 2.0
    )
    if triple_members is not None:
        blocks.append(
            (
                tf_delta[:, triple_members[:, 0]]
                + tf_delta[:, triple_members[:, 1]]
                + tf_delta[:, triple_members[:, 2]]
            )
            / 3.0
        )
    return np.concatenate(blocks, axis=1)


def assign_variant_to_re(
    overlaps: pd.DataFrame, re_sd: pd.Series, variant_col="SNP", re_col="RE"
) -> pd.DataFrame:
    """Keep one RE per variant: the one with the highest openness SD.

    ``overlaps`` is the variant-by-RE intersection; ``re_sd`` gives each RE's
    standard deviation of accessibility across the 42 training samples.
    """
    df = overlaps.copy()
    df["_sd"] = df[re_col].map(re_sd)
    df = df.sort_values("_sd", ascending=False, kind="stable")
    return df.drop_duplicates(subset=[variant_col], keep="first").drop(columns="_sd")
