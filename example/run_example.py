"""End-to-end TICA demo on the bundled toy dataset.

Runs every stage of the method on data small enough for a laptop:

    1. load and standardize the matrices        tica.data
    2. build single / pair / triple features    tica.features
    3. fit TICA-P, then TICA-H on its triples   tica.train, tica.model
    4. score accuracy on held-out tissues       tica.evaluate
    5. TF ablation scores S_i                   tica.ablation
    6. variant scores dO and TF assignment      tica.variant, tica.mapping

Because the toy accessibility was generated from a known sparse set of terms
(``data/ground_truth_terms.tsv``), the demo can also report how many of them
the fit recovers.

    python run_example.py --config config.toy.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import ablation, data, evaluate, features, mapping, model, train  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402


def banner(step: str, title: str) -> None:
    print(f"\n{'=' * 68}\n{step}  {title}\n{'=' * 68}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("variants.out_dir", "output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1 ---
    banner("[1/6]", "Loading matrices and standardizing within each RE")
    td = data.load_training_data(cfg)
    print(td)
    tf_names = td.tf_names
    n_tf = len(tf_names)
    expr = td.rna.to_numpy(float)
    binding = td.binding.to_numpy(float)
    y = td.atac_z.to_numpy(float)
    re_mean = td.atac.mean(axis=1).to_numpy(float)
    re_sd = td.atac.std(axis=1).to_numpy(float)
    n_re, n_sample = y.shape

    # ---------------------------------------------------------------- 2 ---
    banner("[2/6]", "Building single and pair features (TICA-P)")
    pairs = features.pair_index(n_tf)
    pair_expr = features.geometric_mean(expr, pairs)
    expr_p = np.vstack([expr, pair_expr])
    expr_pz = features.zscore_rows(expr_p)
    bind_p = np.hstack(
        [binding, (binding[:, pairs[:, 0]] + binding[:, pairs[:, 1]]) / 2.0]
    )
    X_p = features.build_features(bind_p, expr_pz)
    print(f"TICA-P design matrix: {X_p.shape[0]:,} observations x {X_p.shape[1]:,} features")

    # ---------------------------------------------------------------- 3 ---
    banner("[3/6]", "Fitting TICA-P, then TICA-H on its surviving pairs")
    res_p = train.train(
        X_p, y.ravel(), alpha=float(cfg.require("model.tica_p.alpha")),
        n_re=n_re, n_sample=n_sample,
        learning_rate=float(cfg.require("model.tica_p.learning_rate")),
        epochs=int(cfg.require("model.tica_p.epochs")),
        batch_res=int(cfg.require("model.tica_p.batch_res")),
        device=args.device,
    )
    coef_p = res_p.model.coef_
    pair_coef = coef_p[n_tf:]
    print(f"non-zero pair terms: {(pair_coef != 0).sum():,} of {len(pair_coef):,}")

    triples = features.select_triples(pair_coef, n_tf)
    if len(triples) == 0:
        sys.exit("no pair survived; raise model.tica_p.epochs or lower its alpha")
    triple_expr = features.geometric_mean(expr, triples)
    expr_h = np.vstack([expr, pair_expr, triple_expr])
    expr_hz = features.zscore_rows(expr_h)
    bind_h = np.hstack(
        [
            bind_p,
            (
                binding[:, triples[:, 0]]
                + binding[:, triples[:, 1]]
                + binding[:, triples[:, 2]]
            ) / 3.0,
        ]
    )
    X_h = features.build_features(bind_h, expr_hz)
    print(f"TICA-H design matrix: {X_h.shape[0]:,} observations x {X_h.shape[1]:,} features")
    res_h = train.train(
        X_h, y.ravel(), alpha=float(cfg.require("model.tica_h.alpha")),
        n_re=n_re, n_sample=n_sample,
        learning_rate=float(cfg.require("model.tica_h.learning_rate")),
        epochs=int(cfg.require("model.tica_h.epochs")),
        batch_res=int(cfg.require("model.tica_h.batch_res")),
        device=args.device,
    )
    coef_h = res_h.model.coef_

    # how much of the planted truth came back?
    truth_path = Path("data/ground_truth_terms.tsv")
    if truth_path.exists():
        truth = pd.read_csv(truth_path, sep="\t")
        names = (
            tf_names
            + features.pair_names(tf_names, pairs)["combined"].tolist()
            + [
                f"{tf_names[a]}_{tf_names[b]}_{tf_names[c]}"
                for a, b, c in triples
            ]
        )
        nz = {n for n, b in zip(names, coef_h) if b != 0}
        hit = truth.term.isin(nz).sum()
        print(
            f"planted terms recovered by TICA-H: {hit}/{len(truth)} "
            f"({(coef_h != 0).sum():,} non-zero of {len(coef_h):,})"
        )

    # ---------------------------------------------------------------- 4 ---
    banner("[4/6]", "Prediction accuracy, on the openness scale")
    preds = {}
    for name, (X, res) in {"TICA-P": (X_p, res_p), "TICA-H": (X_h, res_h)}.items():
        y_hat = (X @ res.model.coef_ + res.model.intercept_).reshape(n_re, n_sample)
        preds[name] = model.predict_openness(y_hat, re_mean[:, None], re_sd[:, None])
    observed = td.atac.to_numpy(float)
    table = evaluate.compare_methods(observed, preds)
    summary = table.groupby("method")[["pcc", "rmse"]].mean().round(4)
    print(summary.to_string())
    table.to_csv(out_dir / "per_re_accuracy.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- 5 ---
    banner("[5/6]", "TF ablation scores")
    tissue_expr = data.tissue_mean_expression(td.rna)
    parts = ablation.ablation_impacts(
        tissue_expr.to_numpy(float),
        single_beta=coef_h[:n_tf],
        pair_beta=coef_h[n_tf : n_tf + len(pairs)],
        pair_members=pairs,
        triple_beta=coef_h[n_tf + len(pairs) :],
        triple_members=triples,
    )
    signed, ranked = ablation.ablation_table(
        parts, tf_names, list(tissue_expr.columns)
    )
    signed.to_csv(out_dir / "ablation_signed_TF_by_tissue.tsv", sep="\t")
    ranked.to_csv(out_dir / "ablation_scores.tsv", sep="\t")
    print("top 5 TFs by ablation score S_i:")
    print(ranked.head(5).to_string())

    # ---------------------------------------------------------------- 6 ---
    banner("[6/6]", "Variant scores and variant-to-TF assignment")
    from tica.variant import delta_openness, term_binding_delta, tissue_weights

    vd = pd.read_csv(cfg.require("variants.binding_delta"), sep="\t")
    tf_delta = vd[tf_names].to_numpy(float)

    # the context a variant is scored in: standardized expression averaged
    # within each tissue, one column per tissue
    expr_hz_tissue = (
        pd.DataFrame(expr_hz, columns=list(td.rna.columns))
        .T.groupby(level=0)
        .mean()
        .T
    )
    tissue = expr_hz_tissue.columns[0]
    weights = tissue_weights(coef_h, expr_hz_tissue, tissue)

    binding_delta = term_binding_delta(tf_delta, pairs, triples)
    d_open = delta_openness(binding_delta, weights, re_sd[vd.re_index.to_numpy()])
    scored = pd.DataFrame(
        {"SNP": vd.SNP, "tissue": tissue, "delta_O": d_open, "abs_delta_O": np.abs(d_open)}
    ).sort_values("abs_delta_O", ascending=False)
    scored.to_csv(out_dir / "variant_scores.tsv", sep="\t", index=False)
    print(f"scored {len(scored)} variants in context '{tissue}'; strongest:")
    print(scored.head(5).to_string(index=False))

    w = mapping.ablation_weights(signed, tf_names, tissue="sum")
    assigned = mapping.assign_tf(vd.SNP.to_numpy(), tf_delta, w, tf_names)
    assigned.to_csv(out_dir / "variant_tf_assignment.tsv", sep="\t", index=False)
    n_ok = assigned["TF_tica"].notna().sum()
    print(f"\nassigned {n_ok}/{len(assigned)} variants to a single TF")
    print(assigned.dropna(subset=["TF_tica"]).head(5).to_string(index=False))

    print(f"\nAll outputs written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
