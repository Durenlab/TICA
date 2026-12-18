"""Single, pair and triple TF features.

Methods, "Feature construction".

A feature is built in three steps:

1. every TF, pair or triple gets a **binding score** in the RE and an
   **expression score** in the sample.  For a single TF these are its motif
   count and its expression; for a pair or triple each is the geometric mean
   over the member TFs;
2. the expression score is standardized across samples;
3. the feature is the product of the binding score and the standardized
   expression score.

TICA-P uses 190 single and 17,955 pair features.  TICA-H adds 461,760 triple
features, formed by combining each of the 3,150 pairs with a non-zero TICA-P
coefficient with every single TF and removing duplicates, for 479,905 in all.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

EPS = 1e-8


def pair_index(n_tf: int) -> np.ndarray:
    """All unordered TF pairs as an (n_pair, 2) array of TF indices.

    The order — ``itertools.combinations(range(n_tf), 2)`` — is the order of
    the pair block in every coefficient vector, so it must not change.
    """
    return np.asarray(list(itertools.combinations(range(n_tf), 2)), dtype=int)


def pair_names(tf_names, idx: np.ndarray | None = None) -> pd.DataFrame:
    """Readable names for the pair features: ``TF1_TF2``."""
    tf_names = np.asarray(tf_names, dtype=object)
    idx = pair_index(len(tf_names)) if idx is None else idx
    df = pd.DataFrame({"I1": tf_names[idx[:, 0]], "I2": tf_names[idx[:, 1]]})
    df["combined"] = df["I1"] + "_" + df["I2"]
    return df


def geometric_mean(expression: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Geometric mean of an expression matrix over the members of each term.

    Parameters
    ----------
    expression : (n_tf, n_sample) expression, log2(1 + TPM)
    members : (n_term, k) TF indices, k = 1, 2 or 3

    Returns
    -------
    (n_term, n_sample) expression score for each term
    """
    members = np.atleast_2d(members)
    k = members.shape[1]
    product = expression[members[:, 0]]
    for col in range(1, k):
        product = product * expression[members[:, col]]
    if k == 1:
        return product
    if k == 2:
        return np.sqrt(product)
    return np.cbrt(product)


def zscore_rows(matrix: np.ndarray) -> np.ndarray:
    """Standardize each row across samples.

    Single, pair and triple expression scores are stacked and standardized
    row-wise **together**, so every fitted coefficient is per unit of z.  This
    is what makes the single-TF ablation term a z-scale term as well (see
    ``tica.ablation``).
    """
    mu = matrix.mean(axis=1, keepdims=True)
    sd = matrix.std(axis=1, ddof=1, keepdims=True)
    return (matrix - mu) / (sd + EPS)


def build_features(
    binding: np.ndarray,
    expression_z: np.ndarray,
    re_index: np.ndarray | None = None,
) -> np.ndarray:
    """Feature matrix for one block of REs.

    Parameters
    ----------
    binding : (n_re, n_term) binding score of each term in each RE
    expression_z : (n_term, n_sample) standardized expression score
    re_index : optional subset of RE rows

    Returns
    -------
    (n_re * n_sample, n_term) design matrix, REs varying slowest — one row per
    (RE, sample) observation, matching the flattened outcome ``atac_z``.
    """
    if re_index is not None:
        binding = binding[re_index]
    n_re, n_term = binding.shape
    n_sample = expression_z.shape[1]
    out = np.empty((n_re * n_sample, n_term), dtype=np.float32)
    for s in range(n_sample):
        out[s::n_sample] = binding * expression_z[:, s]
    return out


def select_triples(pair_coef: np.ndarray, n_tf: int) -> np.ndarray:
    """Triples for TICA-H: each non-zero TICA-P pair combined with every TF.

    Returns an (n_triple, 3) array of sorted TF indices with duplicates
    removed.  With the published TICA-P coefficients this gives 461,760
    triples from 3,150 non-zero pairs.
    """
    pairs = pair_index(n_tf)
    live = pairs[np.flatnonzero(pair_coef != 0)]
    triples = set()
    for i, j in live:
        for k in range(n_tf):
            if k in (i, j):
                continue
            triples.add(tuple(sorted((int(i), int(j), k))))
    return np.asarray(sorted(triples), dtype=int)
