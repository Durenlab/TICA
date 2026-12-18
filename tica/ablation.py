"""TF ablation score.

Methods, "TF ablation impacts and summary score".

To measure what TF *i* contributes to a trained model, its expression is set
to zero *in silico* in tissue *t*.  Because pair and triple expression scores
are geometric means, every term containing *i* then becomes zero.  All
expression features are standardized across tissues, so removing a TF also
moves that feature's mean and standard deviation; the ablated value is
re-standardized with the updated moments.  The change in a term's
contribution is its coefficient times the difference in standardized value,

    beta_A * (Z[A, t] - Z_ablated[A, t]),

summed over every term containing *i* to give the signed impact in tissue
*t*, and the absolute per-tissue impacts are summed over tissues to give the
TF's ablation score S_i.

Single-TF terms are treated the same way as pair and triple terms.  During
training the single, pair and triple expression features were stacked and
standardized together, so a single-TF coefficient is also per unit of z; an
earlier version of this code scored single terms against raw log2 expression,
which put them on the wrong scale.  The correction changes the TICA-H score
little — single terms are about 0.6% of it — but it is the version used in
the manuscript.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8
CHUNK_SIZE = 25_000


def _updated_z(q, mu, sd, n_tissue):
    """Standardized value of an ablated feature, with moments updated.

    ``q`` is the feature's value before ablation and it becomes 0, so the
    change is ``delta = -q``.  The mean shifts by ``delta / T`` and the sum of
    squared errors is updated in closed form, which avoids recomputing the
    moments of every feature for every (TF, tissue) pair.
    """
    delta = -q
    mu_new = mu + delta / n_tissue
    sse_new = (
        (n_tissue - 1) * sd**2
        + 2 * delta * (q - mu)
        + delta**2 * (n_tissue - 1) / n_tissue
    )
    sd_new = np.sqrt(np.maximum(sse_new, 0) / (n_tissue - 1))
    return (q + delta - mu_new) / (sd_new + EPS)


def term_impacts(
    expression_score: np.ndarray,
    beta: np.ndarray,
    members: np.ndarray,
    n_tissue: int,
    n_tf: int,
) -> np.ndarray:
    """Signed contribution change of one block of terms, per TF and tissue.

    Parameters
    ----------
    expression_score : (n_term, n_tissue) expression score of each term
        (the TF's own expression, or the geometric mean over a pair or
        triple), before standardization
    beta : (n_term,) fitted coefficients; zero coefficients are skipped
    members : (n_term, k) TF indices making up each term, k = 1, 2 or 3
    n_tissue, n_tf : dimensions

    Returns
    -------
    (n_tf, n_tissue) signed impact, accumulated over the terms that contain
    each TF
    """
    out = np.zeros((n_tf, n_tissue))
    mu = expression_score.mean(axis=1, keepdims=True)
    sd = expression_score.std(axis=1, ddof=1, keepdims=True)
    keep = np.flatnonzero(beta != 0)
    for start in range(0, len(keep), CHUNK_SIZE):
        rows = keep[start : start + CHUNK_SIZE]
        q, m, s = expression_score[rows], mu[rows], sd[rows]
        delta = beta[rows, None] * (
            (q - m) / (s + EPS) - _updated_z(q, m, s, n_tissue)
        )
        for col in range(members.shape[1]):
            np.add.at(out, members[rows, col], delta)
    return out


def ablation_impacts(
    tissue_expression: np.ndarray,
    single_beta: np.ndarray,
    pair_beta: np.ndarray,
    pair_members: np.ndarray,
    triple_beta: np.ndarray | None = None,
    triple_members: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Signed ablation impact per TF and tissue, split by term order.

    Parameters
    ----------
    tissue_expression : (n_tf, n_tissue) log2(1 + TPM), averaged within tissue
    single_beta, pair_beta, triple_beta : coefficient blocks of the model
    pair_members, triple_members : TF indices of each pair / triple

    Returns
    -------
    dict with keys ``single``, ``pair`` and (for TICA-H) ``triple``, each an
    (n_tf, n_tissue) array.  Their sum is the full signed impact.
    """
    n_tf, n_tissue = tissue_expression.shape
    self_index = np.arange(n_tf)[:, None]

    pair_score = np.sqrt(
        tissue_expression[pair_members[:, 0]] * tissue_expression[pair_members[:, 1]]
    )

    parts = {
        "single": term_impacts(
            tissue_expression, single_beta, self_index, n_tissue, n_tf
        ),
        "pair": term_impacts(pair_score, pair_beta, pair_members, n_tissue, n_tf),
    }

    if triple_beta is not None and triple_members is not None:
        triple_score = np.cbrt(
            tissue_expression[triple_members[:, 0]]
            * tissue_expression[triple_members[:, 1]]
            * tissue_expression[triple_members[:, 2]]
        )
        parts["triple"] = term_impacts(
            triple_score, triple_beta, triple_members, n_tissue, n_tf
        )
    return parts


def ablation_score(parts: dict[str, np.ndarray]) -> np.ndarray:
    """S_i: the absolute per-tissue impacts, summed over tissues."""
    signed = sum(parts.values())
    return np.abs(signed).sum(axis=1)


def ablation_table(
    parts: dict[str, np.ndarray], tf_names, tissue_names
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: the signed TF x tissue table and the ranked S_i."""
    signed = pd.DataFrame(sum(parts.values()), index=tf_names, columns=tissue_names)
    signed.index.name = "TF"
    score = signed.abs().sum(axis=1).rename("ablation_score")
    ranked = score.to_frame().assign(
        rank=score.rank(ascending=False, method="first").astype(int)
    )
    return signed, ranked.sort_values("rank")
