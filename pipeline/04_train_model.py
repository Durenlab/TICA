#!/usr/bin/env python
"""Step 4 — fit TICA-P or TICA-H.

Methods, "Modeling tissue specific chromatin accessibility".

    python pipeline/04_train_model.py --config config.yaml --model tica_p
    python pipeline/04_train_model.py --config config.yaml --model tica_h

TICA-H needs the TICA-P coefficients: its triples are built from the pairs
TICA-P kept, so run ``--model tica_p`` first.

Writes to ``<out_dir>/``:
    <model>.pth                 the trained state dict
    <model>_coef.tsv            coefficients, named, non-zero only
    <model>_triples.tsv         (TICA-H) the selected triples
    <model>_loss.tsv            per-epoch loss, for the training curve
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import data, features, train  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--select-alpha",
        action="store_true",
        help="run ElasticNetCV instead of using the alpha in config.yaml",
    )
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("model.out_dir", "results/models"))
    out_dir.mkdir(parents=True, exist_ok=True)

    td = data.load_training_data(cfg)
    print(td, flush=True)

    tf_names = td.tf_names
    n_tf = len(tf_names)
    expr = td.rna.to_numpy(float)
    binding = td.binding.to_numpy(float)
    y = td.atac_z.to_numpy(float)
    n_re, n_sample = y.shape

    pairs = features.pair_index(n_tf)
    pair_expr = features.geometric_mean(expr, pairs)
    pair_bind = (binding[:, pairs[:, 0]] + binding[:, pairs[:, 1]]) / 2.0

    triples = None
    if args.model == "tica_p":
        expr_raw = np.vstack([expr, pair_expr])
        bind = np.hstack([binding, pair_bind])
        names = tf_names + features.pair_names(tf_names, pairs)["combined"].tolist()
    else:
        coef_p = _load_pair_coef(out_dir, n_tf, len(pairs))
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
        names = (
            tf_names
            + features.pair_names(tf_names, pairs)["combined"].tolist()
            + [f"{tf_names[a]}_{tf_names[b]}_{tf_names[c]}" for a, b, c in triples]
        )

    # single, pair and triple expression scores are standardized together
    expr_z = features.zscore_rows(expr_raw)
    X = features.build_features(bind, expr_z)
    print(f"design matrix: {X.shape[0]:,} observations x {X.shape[1]:,} features", flush=True)

    if args.select_alpha:
        alpha = train.select_alpha(X, y.ravel())
        print(f"ElasticNetCV selected alpha = {alpha:g}", flush=True)
    else:
        alpha = float(cfg.require(f"model.{args.model}.alpha"))

    result = train.train(
        X,
        y.ravel(),
        alpha=alpha,
        n_re=n_re,
        n_sample=n_sample,
        learning_rate=float(cfg.require(f"model.{args.model}.learning_rate")),
        epochs=int(cfg.require(f"model.{args.model}.epochs")),
        batch_res=int(cfg.require(f"model.{args.model}.batch_res")),
        device=args.device,
    )

    coef = result.model.coef_
    torch.save(result.model.state_dict(), out_dir / f"{args.model}.pth")
    nz = np.flatnonzero(coef != 0)
    pd.DataFrame({"term": [names[i] for i in nz], "index": nz, "beta": coef[nz]}).to_csv(
        out_dir / f"{args.model}_coef.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        {"epoch": range(len(result.loss_history)),
         "loss": result.loss_history, "mse": result.mse_history}
    ).to_csv(out_dir / f"{args.model}_loss.tsv", sep="\t", index=False)
    if triples is not None:
        pd.DataFrame(triples, columns=["Column1", "Column2", "Column3"]).to_csv(
            out_dir / f"{args.model}_triples.tsv", sep="\t", index=False
        )

    print(
        f"best epoch {result.best_epoch}, {len(nz):,} non-zero of {len(coef):,}\n"
        f"written to {out_dir.resolve()}"
    )


def _load_pair_coef(out_dir: Path, n_tf: int, n_pair: int) -> np.ndarray:
    from tica.model import load_coef

    path = out_dir / "tica_p.pth"
    if not path.exists():
        sys.exit(
            f"{path} not found — fit TICA-P first:\n"
            "  python pipeline/04_train_model.py --config config.yaml --model tica_p"
        )
    return load_coef(str(path), n_tf + n_pair)


if __name__ == "__main__":
    main()
