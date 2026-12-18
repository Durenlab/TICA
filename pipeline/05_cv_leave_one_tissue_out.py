#!/usr/bin/env python
"""Step 5 — leave-one-tissue-out cross-validation.

Methods, "Evaluation across tissues and REs".

    python pipeline/05_cv_leave_one_tissue_out.py --config config.yaml --model tica_h

Each of the 23 tissues is held out in turn: the model is refitted on the
samples from the other 22 with alpha fixed at the value selected on the full
data, and openness is predicted for the held-out samples. Every prediction
therefore comes from a model that never saw that tissue.

Two things are deliberate and easy to get wrong:

- **openness and expression are standardized across the full sample set
  before the split**, not within each training fold. The standardization
  defines what the model is asked to explain, so it is part of the data, not
  of the fold.
- **alpha is not re-selected per fold.** It is fixed at the published value,
  so folds differ only in which samples they saw.

Accuracy is measured on predicted openness, never on z.

Outputs in ``<out_dir>/``:
    <model>_loto_predictions.tsv   RE x sample predicted openness
    <model>_loto_per_re.tsv        per-RE PCC and RMSE
    <model>_loto_summary.tsv       mean PCC and RMSE per held-out tissue
    <model>_loto_<tissue>.pth      each fold's model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import data, evaluate, features, model as tica_model, train  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], default="tica_h")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-folds", action="store_true", help="keep each fold's model")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("model.out_dir", "results/models"))
    out_dir.mkdir(parents=True, exist_ok=True)

    td = data.load_training_data(cfg)
    tf_names = td.tf_names
    n_tf = len(tf_names)
    expr = td.rna.to_numpy(float)
    binding = td.binding.to_numpy(float)
    observed = td.atac.to_numpy(float)
    y = td.atac_z.to_numpy(float)              # standardized on the FULL set
    re_mean = td.atac.mean(axis=1).to_numpy(float)[:, None]
    re_sd = td.atac.std(axis=1).to_numpy(float)[:, None]
    n_re, n_sample = y.shape

    pairs = features.pair_index(n_tf)
    pair_expr = features.geometric_mean(expr, pairs)
    pair_bind = (binding[:, pairs[:, 0]] + binding[:, pairs[:, 1]]) / 2.0

    if args.model == "tica_p":
        expr_raw = np.vstack([expr, pair_expr])
        bind = np.hstack([binding, pair_bind])
    else:
        triple_path = out_dir / "tica_h_triples.tsv"
        if not triple_path.exists():
            sys.exit(f"{triple_path} not found — run step 4 for tica_h first")
        triples = pd.read_csv(triple_path, sep="\t")[
            ["Column1", "Column2", "Column3"]
        ].to_numpy(int)
        triple_expr = features.geometric_mean(expr, triples)
        triple_bind = (
            binding[:, triples[:, 0]]
            + binding[:, triples[:, 1]]
            + binding[:, triples[:, 2]]
        ) / 3.0
        expr_raw = np.vstack([expr, pair_expr, triple_expr])
        bind = np.hstack([binding, pair_bind, triple_bind])

    expr_z = features.zscore_rows(expr_raw)    # also on the FULL set
    X = features.build_features(bind, expr_z)  # (n_re * n_sample, n_term)

    alpha = float(cfg.require(f"model.{args.model}.alpha"))
    folds = train.leave_one_tissue_out(td.tissues)
    print(f"{len(folds)} folds, alpha fixed at {alpha:g}", flush=True)

    predicted = np.full_like(observed, np.nan, dtype=float)
    rows = []

    for i, (tissue, train_cols, test_cols) in enumerate(folds, 1):
        print(f"\n[{i}/{len(folds)}] holding out {tissue} "
              f"({len(test_cols)} samples)", flush=True)

        tr_rows = _rows_for(train_cols, n_re, n_sample)
        res = train.train(
            X[tr_rows],
            y[:, train_cols].ravel(),
            alpha=alpha,
            n_re=n_re,
            n_sample=len(train_cols),
            learning_rate=float(cfg.require(f"model.{args.model}.learning_rate")),
            epochs=int(cfg.require(f"model.{args.model}.epochs")),
            batch_res=int(cfg.require(f"model.{args.model}.batch_res")),
            device=args.device,
            verbose=False,
        )

        te_rows = _rows_for(test_cols, n_re, n_sample)
        y_hat = (X[te_rows] @ res.model.coef_ + res.model.intercept_)
        y_hat = y_hat.reshape(n_re, len(test_cols))
        predicted[:, test_cols] = tica_model.predict_openness(y_hat, re_mean, re_sd)

        pcc = evaluate.per_re_pcc(observed[:, test_cols], predicted[:, test_cols])
        rmse = evaluate.per_re_rmse(observed[:, test_cols], predicted[:, test_cols])
        rows.append({"tissue": tissue, "n_samples": len(test_cols),
                     "mean_pcc": float(np.nanmean(pcc)),
                     "mean_rmse": float(np.nanmean(rmse))})
        print(f"    mean per-RE PCC {rows[-1]['mean_pcc']:.4f}  "
              f"RMSE {rows[-1]['mean_rmse']:.4f}", flush=True)

        if args.save_folds:
            torch.save(res.model.state_dict(), out_dir / f"{args.model}_loto_{tissue}.pth")

    pred_df = pd.DataFrame(predicted, index=td.atac.index, columns=td.atac.columns)
    pred_df.to_csv(out_dir / f"{args.model}_loto_predictions.tsv", sep="\t")

    pd.DataFrame({
        "re_index": td.atac.index,
        "pcc": evaluate.per_re_pcc(observed, predicted),
        "rmse": evaluate.per_re_rmse(observed, predicted),
    }).to_csv(out_dir / f"{args.model}_loto_per_re.tsv", sep="\t", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"{args.model}_loto_summary.tsv", sep="\t", index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\noverall mean per-RE PCC "
          f"{np.nanmean(evaluate.per_re_pcc(observed, predicted)):.4f}")
    print(f"written to {out_dir.resolve()}")


def _rows_for(cols, n_re: int, n_sample: int) -> np.ndarray:
    """Row indices of the flattened design matrix for a set of sample columns."""
    cols = np.asarray(cols)
    return (np.arange(n_re)[:, None] * n_sample + cols[None, :]).ravel()


if __name__ == "__main__":
    main()
