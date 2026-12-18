"""Prediction accuracy.

Methods, "Evaluation across tissues and REs".

Accuracy is always measured on **predicted openness**, not on the
standardized scale the model is fitted on: a prediction is mapped back with
``mu[r] + sigma[r] * y_hat`` first (:func:`tica.model.predict_openness`).
For each RE we take the Pearson correlation and the RMSE between predicted
and observed openness across samples, compare the distributions of those
per-RE values between methods, and summarize each distribution by its mean.

Both PCC and RMSE are computed on the log2(1 + x) scale, the scale the model
is fitted on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def per_re_pcc(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Pearson correlation across samples, one value per RE (row)."""
    observed, predicted = _check(observed, predicted)
    o = observed - observed.mean(axis=1, keepdims=True)
    p = predicted - predicted.mean(axis=1, keepdims=True)
    num = (o * p).sum(axis=1)
    den = np.sqrt((o**2).sum(axis=1) * (p**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def per_re_rmse(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Root mean squared error across samples, one value per RE."""
    observed, predicted = _check(observed, predicted)
    return np.sqrt(((observed - predicted) ** 2).mean(axis=1))


def per_tissue_pcc(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Pearson correlation across REs, one value per sample (column)."""
    return per_re_pcc(observed.T, predicted.T)


def per_tissue_rmse(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """RMSE across REs, one value per sample."""
    return per_re_rmse(observed.T, predicted.T)


def compare_methods(
    observed: np.ndarray, predictions: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Per-RE PCC and RMSE for several methods, with their means.

    Parameters
    ----------
    observed : (n_re, n_sample) observed openness
    predictions : method name -> (n_re, n_sample) predicted openness

    Returns
    -------
    A long table of per-RE values, one row per (RE, method).  Take
    ``df.groupby("method").mean()`` for the summary reported in the figures.
    """
    frames = []
    for name, pred in predictions.items():
        frames.append(
            pd.DataFrame(
                {
                    "method": name,
                    "re_index": np.arange(observed.shape[0]),
                    "pcc": per_re_pcc(observed, pred),
                    "rmse": per_re_rmse(observed, pred),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def paired_test(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided"):
    """Wilcoxon signed-rank test between two methods' per-RE values.

    REs where either value is missing are dropped pairwise.
    """
    mask = np.isfinite(a) & np.isfinite(b)
    return stats.wilcoxon(a[mask], b[mask], alternative=alternative)


def _check(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape:
        raise ValueError(
            f"shape mismatch: observed {observed.shape}, predicted {predicted.shape}"
        )
    return observed, predicted
