"""TICA — TF Interaction-based Chromatin Accessibility.

A linear elastic-net model of chromatin accessibility built on single-TF,
TF-pair and TF-triple features, fitted on accessibility standardized within
each regulatory element so that it explains change between contexts rather
than difference between genomic locations.

Modules
-------
config      read ``config.yaml`` and resolve paths
data        build the openness / expression / binding matrices, select REs
            and TFs, z-score accessibility
features    single, pair and triple features (geometric means, z-scoring)
model       the elastic-net linear model, with proximal soft-thresholding
train       training loop, alpha selection, leave-one-tissue-out folds
evaluate    per-RE and per-tissue PCC and RMSE
variant     allele substitution, motif rescan and the variant score dO
ablation    the TF ablation score S_i
mapping     the TF mapping score s_iv and variant-to-TF assignment

The published figures were produced with the scripts in ``analysis/`` and
``figures/``, which import this package.
"""

__version__ = "1.0.0"

__all__ = [
    "config",
    "data",
    "features",
    "model",
    "train",
    "evaluate",
    "variant",
    "ablation",
    "mapping",
]
