"""Training matrices: openness, TF expression, TF binding.

Methods, "Data sources and RE selection" and "Openness and expression".

The published model was trained on 42 ENCODE samples spanning 23 tissues.
REs are 500-bp intervals centred on ATAC peak centres; accessibility is the
PECA openness score (read density in the RE over its local 1-Mb background).
REs and TFs are selected by variance across samples after a log transform,
and accessibility is then standardized **within each RE**, so the model
learns between-context change rather than between-region difference.

This module is a cleaned version of ``norm_np()`` from the working tree: same
arithmetic, paths taken from ``config.yaml`` instead of hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# The variance cut-offs that produced the published matrices. They are the
# empirical thresholds that select the top 190 TFs and 11,229 REs on the
# ENCODE 42-sample panel; the Methods quote them as "a threshold of 0.5" on
# the ln(1+x) scale, which is the same cut on the log2 scale used here.
TF_VARIANCE_CUTOFF = 1.04
RE_VARIANCE_CUTOFF = 1.0406817486511817
EPS = 1e-10


@dataclass
class TrainingData:
    """The matrices the model is fitted on.

    Attributes
    ----------
    rna : TF x sample, log2(1 + TPM), 190 selected TFs
    atac : RE x sample, log2(1 + openness), 11,229 selected REs
    atac_z : `atac` standardized within each RE — the regression outcome y
    binding : RE x TF motif counts for the selected REs and TFs
    tissues : one tissue label per sample column
    """

    rna: pd.DataFrame
    atac: pd.DataFrame
    atac_z: pd.DataFrame
    binding: pd.DataFrame
    tissues: list[str]

    @property
    def tf_names(self) -> list[str]:
        return list(self.rna.index.astype(str))

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        return (
            f"TrainingData({self.atac.shape[0]} REs x {self.atac.shape[1]} samples, "
            f"{self.rna.shape[0]} TFs, {len(set(self.tissues))} tissues)"
        )


def load_training_data(cfg) -> TrainingData:
    """Build the training matrices described in the Methods.

    Parameters
    ----------
    cfg : tica.config.Config

    Returns
    -------
    TrainingData
    """
    tf_cut = float(cfg.get("training.tf_variance_cutoff", TF_VARIANCE_CUTOFF))
    re_cut = float(cfg.get("training.re_variance_cutoff", RE_VARIANCE_CUTOFF))
    openness_path = cfg.get_path("training.openness")
    expression_path = cfg.get_path("training.expression")
    sample_path = cfg.get_path("training.sample_table")
    binding_path = cfg.get_path("training.binding_matrix")
    tf_catalog = cfg.get_path("training.tf_catalog")

    atac = pd.read_csv(openness_path, sep="\t", comment="t", header=None)
    rna = pd.read_csv(expression_path, sep="\t", header=None, index_col=0)
    samples = pd.read_csv(sample_path, sep="\t", header=None)
    tf_col = pd.read_csv(tf_catalog, sep="\t", header=None)

    # one tissue label per sample column (sample ids are "<tissue>_<replicate>")
    tissues = samples[0].astype(str).str.split("_", expand=True)[0].tolist()

    # --- expression: log2(1 + TPM), keep the high-variance TFs --------------
    rna.index.name = ""
    rna = np.log2(rna + 1)
    rna.columns = tissues
    rna_hv = rna[rna.var(axis=1) > tf_cut]

    # --- accessibility: log2(1 + openness), keep the high-variance REs ------
    atac = atac.drop(atac.columns[[0, 1, 2]], axis=1)  # drop chrom/start/end
    atac = np.log2(atac + 1)
    atac.columns = tissues
    atac_hv = atac[atac.var(axis=1) > re_cut]

    # --- standardize within each RE: this is the model's outcome y ----------
    centred = atac_hv.sub(atac_hv.mean(axis=1), axis=0)
    atac_z = centred.div(centred.std(axis=1) + EPS, axis=0)

    # --- binding: motif counts, restricted to the selected REs and TFs ------
    binding = _read_binding_matrix(binding_path, tf_col[0].astype(str).tolist())
    keep_tfs = [tf for tf in rna_hv.index.astype(str) if tf in set(binding.columns)]
    binding = binding[keep_tfs].iloc[centred.index]
    rna_select = rna_hv.loc[keep_tfs]

    return TrainingData(
        rna=rna_select,
        atac=atac_hv,
        atac_z=atac_z,
        binding=binding,
        tissues=tissues,
    )


def _read_binding_matrix(path: Path, tf_names: list[str]) -> pd.DataFrame:
    """Read the RE x TF motif-count matrix written by the motif scan.

    Accepts the MATLAB ``.mat`` file the original pipeline produced
    (``TF_binding``) or a plain TSV.
    """
    if str(path).endswith((".mat", ".h5", ".hdf5")):
        with h5py.File(path, "r") as fh:
            mat = np.array(fh["TF_binding"])
        return pd.DataFrame(mat, columns=tf_names)
    return pd.read_csv(path, sep="\t", index_col=0)


def tissue_mean_expression(rna: pd.DataFrame) -> pd.DataFrame:
    """Average replicate samples within each tissue (TF x tissue).

    Variant scoring and TF ablation both work on tissue-level profiles, not on
    the 42 individual samples.
    """
    return rna.T.groupby(level=0).mean().T
