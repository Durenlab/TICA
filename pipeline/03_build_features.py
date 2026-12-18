#!/usr/bin/env python
"""Step 3 — build and cache the feature blocks.

Methods, "Feature construction".

    python pipeline/03_build_features.py --config config.yaml --model tica_p
    python pipeline/03_build_features.py --config config.yaml --model tica_h

Each term — a single TF, a pair or a triple — gets a binding score in the RE
and an expression score in the sample. For pairs and triples the expression
score is the geometric mean over the member TFs. Expression scores for all
three orders are then standardized **together**, so every coefficient ends up
per unit of z regardless of term order.

The design matrix itself is not cached: at 479,905 features it is rebuilt in
blocks of REs during training. What is cached is the part that is expensive
and shared — the standardized expression scores, the per-term binding scores
and the term names.

TICA-H needs the TICA-P coefficients to know which triples to build, so run
step 4 for ``tica_p`` before building ``tica_h`` features.

Outputs in ``<out_dir>/``:
    <model>_expression_z.tsv   term x sample, standardized expression score
    <model>_binding.npy        RE x term binding score
    <model>_terms.tsv          term name and order, in feature order
    <model>_triples.tsv        (TICA-H) the selected triples
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import data, features  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402
from tica.model import load_coef  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], required=True)
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("features.out_dir", "results/features"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(cfg.get("model.out_dir", "results/models"))

    td = data.load_training_data(cfg)
    tf_names = td.tf_names
    n_tf = len(tf_names)
    expr = td.rna.to_numpy(float)
    binding = td.binding.to_numpy(float)

    pairs = features.pair_index(n_tf)
    pair_expr = features.geometric_mean(expr, pairs)
    pair_bind = (binding[:, pairs[:, 0]] + binding[:, pairs[:, 1]]) / 2.0
    pair_name = features.pair_names(tf_names, pairs)["combined"].tolist()

    triples = None
    if args.model == "tica_p":
        expr_raw = np.vstack([expr, pair_expr])
        bind = np.hstack([binding, pair_bind])
        names = tf_names + pair_name
        orders = ["single"] * n_tf + ["pair"] * len(pairs)
    else:
        coef_p = load_coef(str(model_dir / "tica_p.pth"), n_tf + len(pairs))
        triples = features.select_triples(coef_p[n_tf:], n_tf)
        print(
            f"{int((coef_p[n_tf:] != 0).sum()):,} non-zero pairs -> "
            f"{len(triples):,} triples",
            flush=True,
        )
        triple_expr = features.geometric_mean(expr, triples)
        triple_bind = (
            binding[:, triples[:, 0]]
            + binding[:, triples[:, 1]]
            + binding[:, triples[:, 2]]
        ) / 3.0
        expr_raw = np.vstack([expr, pair_expr, triple_expr])
        bind = np.hstack([binding, pair_bind, triple_bind])
        names = tf_names + pair_name + [
            f"{tf_names[a]}_{tf_names[b]}_{tf_names[c]}" for a, b, c in triples
        ]
        orders = (
            ["single"] * n_tf + ["pair"] * len(pairs) + ["triple"] * len(triples)
        )

    # all orders standardized together — this is what puts every coefficient
    # on the same z scale
    expr_z = features.zscore_rows(expr_raw)

    pd.DataFrame(expr_z, index=names, columns=td.rna.columns).to_csv(
        out_dir / f"{args.model}_expression_z.tsv", sep="\t"
    )
    np.save(out_dir / f"{args.model}_binding.npy", bind.astype(np.float32))
    pd.DataFrame({"term": names, "order": orders}).to_csv(
        out_dir / f"{args.model}_terms.tsv", sep="\t", index=False
    )
    if triples is not None:
        pd.DataFrame(triples, columns=["Column1", "Column2", "Column3"]).to_csv(
            out_dir / f"{args.model}_triples.tsv", sep="\t", index=False
        )

    print(
        f"{len(names):,} features "
        f"({orders.count('single')} single, {orders.count('pair')} pair, "
        f"{orders.count('triple')} triple)\nwritten to {out_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
