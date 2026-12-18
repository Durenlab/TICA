#!/usr/bin/env python
"""Step 7 — TF ablation scores.

Methods, "TF ablation impacts and summary score".

    python pipeline/07_ablation_scores.py --config config.yaml --model tica_h

Each TF's expression is set to zero in silico, one tissue at a time, and the
change in every term containing it is summed. Expression is averaged within
tissue first: ablation works on tissue-level profiles, not on the individual
samples.

Writes to ``<out_dir>/``:
    <model>_ablation_signed_TF_by_tissue.tsv   signed impact per TF and tissue
    <model>_ablation_abs_impact_TF_by_tissue.tsv   its absolute value
    <model>_ablation_scores.tsv                S_i, ranked

The **abs** table is what step 8 weights the mapping score with: S_i sums the
absolute per-tissue impacts, so summing the signed table instead would let
tissues cancel. The signed table is kept for directional analyses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import ablation, data, features  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402
from tica.model import load_coef  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], default="tica_h")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("model.out_dir", "results/models"))

    td = data.load_training_data(cfg)
    tf_names = td.tf_names
    n_tf = len(tf_names)
    pairs = features.pair_index(n_tf)

    triples = None
    n_feature = n_tf + len(pairs)
    triple_path = out_dir / f"{args.model}_triples.tsv"
    if args.model == "tica_h":
        if not triple_path.exists():
            sys.exit(f"{triple_path} not found — run step 4 for tica_h first")
        triples = pd.read_csv(triple_path, sep="\t")[
            ["Column1", "Column2", "Column3"]
        ].to_numpy(int)
        n_feature += len(triples)

    coef = load_coef(str(out_dir / f"{args.model}.pth"), n_feature)

    # tissue-level expression profiles
    tissue_expr = data.tissue_mean_expression(td.rna)
    print(
        f"{n_tf} TFs x {tissue_expr.shape[1]} tissues, "
        f"{int((coef != 0).sum()):,} non-zero terms",
        flush=True,
    )

    parts = ablation.ablation_impacts(
        tissue_expr.to_numpy(float),
        single_beta=coef[:n_tf],
        pair_beta=coef[n_tf : n_tf + len(pairs)],
        pair_members=pairs,
        triple_beta=coef[n_tf + len(pairs) :] if triples is not None else None,
        triple_members=triples,
    )

    tissues = list(tissue_expr.columns)
    signed, ranked = ablation.ablation_table(parts, tf_names, tissues)

    stem = out_dir / f"{args.model}_ablation"
    signed.to_csv(f"{stem}_signed_TF_by_tissue.tsv", sep="\t")
    signed.abs().to_csv(f"{stem}_abs_impact_TF_by_tissue.tsv", sep="\t")
    ranked.to_csv(f"{stem}_scores.tsv", sep="\t")

    # how much of the score each term order accounts for
    share = {
        k: float(np.median(np.abs(v).sum(1) / np.abs(sum(parts.values())).sum(1)))
        for k, v in parts.items()
    }
    print("median share of |impact| by term order: " +
          ", ".join(f"{k} {100 * v:.1f}%" for k, v in share.items()))
    print("\ntop 10 TFs by S_i:")
    print(ranked.head(10).to_string())
    print(f"\nwritten to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
