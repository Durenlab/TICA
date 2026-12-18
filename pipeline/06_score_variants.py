#!/usr/bin/env python
"""Step 6 — score variants by sequence perturbation.

Methods, "Variant scoring through sequence perturbation".

    python pipeline/06_score_variants.py --config config.yaml \
        --delta delta_chr1.bed --tissue Liver --out liver_chr1.tsv

Each alternative allele is substituted into its RE and the sequence rescanned
with HOMER, exactly as in training (step 2); TF expression is held at the
tissue's profile, so only the binding features change. The score is

    dO = O_hat(alternative) - O_hat(reference).

Fixing the tissue makes the model linear in the binding scores, so dO is a
weighted sum of a variant's motif-count changes. That is what makes 9.4 M
variants across 48 tissues feasible: the rescan is done once per variant and
reused for every tissue.

Input ``--delta`` is the per-variant motif-count change: RE chrom/start/end,
variant chrom/start/end/ref/alt, then one signed alternative-minus-reference
count per TF, in the model's TF order. Build it by rescanning the altered
sequences with step 2 and subtracting the reference scan.

Genome-wide this runs per chromosome as a Slurm array; see
``pipeline/slurm/score_variants.sbatch``.

Outputs, per tissue:
    <out>              SNP, signed score, |dO|, and the RE it was scored in
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica.config import Config, add_config_argument  # noqa: E402
from tica.features import pair_index  # noqa: E402
from tica.model import load_coef  # noqa: E402
from tica.variant import delta_openness, term_binding_delta, tissue_weights  # noqa: E402

RE_COLS = ["re_chr", "re_start", "re_end"]
VAR_COLS = ["snp_chr", "snp_start", "snp_end", "ref", "alt"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--delta", required=True)
    parser.add_argument("--tissue", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], default="tica_h")
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    cfg = Config.load(args.config)
    model_dir = Path(cfg.get("model.out_dir", "results/models"))
    feat_dir = Path(cfg.get("features.out_dir", "results/features"))
    matrix_dir = Path(cfg.get("training.out_dir", "results/matrices"))

    # ---- model, terms and the tissue's weights --------------------------
    expr_z = pd.read_csv(feat_dir / f"{args.model}_expression_z.tsv",
                         sep="\t", index_col=0)
    tf_names = list(
        pd.read_csv(feat_dir / f"{args.model}_terms.tsv", sep="\t")
        .query("order == 'single'")["term"].astype(str)
    )
    n_tf = len(tf_names)
    pairs = pair_index(n_tf)
    triples = None
    if args.model == "tica_h":
        triples = pd.read_csv(model_dir / "tica_h_triples.tsv", sep="\t")[
            ["Column1", "Column2", "Column3"]
        ].to_numpy(int)

    coef = load_coef(str(model_dir / f"{args.model}.pth"), expr_z.shape[0])

    # expression is averaged within tissue; the column must exist
    expr_tissue = expr_z.T.groupby(level=0).mean().T
    if args.tissue not in expr_tissue.columns:
        sys.exit(
            f"tissue '{args.tissue}' not among the contexts: "
            f"{', '.join(map(str, expr_tissue.columns[:10]))}..."
        )
    weights = tissue_weights(coef, expr_tissue, args.tissue)

    # ---- RE standard deviations, to return dO to the openness scale -----
    # Coordinates are read as strings on both sides: the delta files keep
    # them as text, and an int/str mismatch would join to all-NaN silently.
    re_std = pd.read_csv(matrix_dir / "re_std.tsv", sep="\t",
                         dtype={c: str for c in RE_COLS})
    if not set(RE_COLS).issubset(re_std.columns):
        sys.exit(
            f"{matrix_dir / 're_std.tsv'} has no {RE_COLS} columns — rerun "
            "pipeline/01_build_matrices.py to regenerate it."
        )
    re_std = re_std.set_index(RE_COLS)["std"].astype(float)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = True
    n_in = n_out = 0

    names = RE_COLS + VAR_COLS + tf_names
    reader = pd.read_csv(
        args.delta, sep="\t", header=None, names=names,
        dtype={**{c: str for c in RE_COLS + VAR_COLS},
               **{t: np.int16 for t in tf_names}},
        chunksize=args.chunksize,
    )

    for chunk in reader:
        n_in += len(chunk)
        tf_delta = chunk[tf_names].to_numpy(np.float32)
        binding_delta = term_binding_delta(tf_delta, pairs, triples)

        key = pd.MultiIndex.from_frame(chunk[RE_COLS])
        sd = re_std.reindex(key).to_numpy(float)
        if np.isnan(sd).all():
            sys.exit(
                "no RE in this delta file matched re_std.tsv — check that "
                "both were built from the same RE set and assembly."
            )

        signed = delta_openness(binding_delta, weights, sd)

        df = chunk[RE_COLS + VAR_COLS].copy()
        df["signed_score"] = signed
        df["abs_score"] = np.abs(signed)
        df = _collapse(df)
        n_out += len(df)

        df.to_csv(out, sep="\t", index=False, header=first,
                  mode="w" if first else "a", na_rep="NA")
        first = False
        print(f"  {n_in:,} rows -> {n_out:,} variants", flush=True)

    print(f"\ntissue {args.tissue}: {n_in:,} RE-variant rows -> "
          f"{n_out:,} scored variants -> {out}")


def _collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per variant, as the production scorer does it.

    A variant can appear several times for the same RE (overlapping records)
    and in several REs. Duplicate (RE, variant) rows are collapsed to the
    mean magnitude carrying the sign of the summed score; then one RE is kept
    per variant.

    > The Methods say the RE kept is the one with the highest accessibility
    > standard deviation. The production scorer keeps the one with the
    > largest |dO|, which is |dz| x SD and so is not the same choice. This
    > follows the production scorer, because that is what produced the
    > published scores.
    """
    key = RE_COLS + VAR_COLS
    g = df.groupby(key, as_index=False).agg(
        abs_score=("abs_score", "mean"),
        score_sum=("signed_score", "sum"),
    )
    g["signed_score"] = g["abs_score"] * np.where(g["score_sum"] >= 0, 1, -1)

    idx = g.groupby(VAR_COLS)["abs_score"].idxmax()
    g = g.loc[idx].copy()

    g["SNP"] = (
        g["snp_chr"].astype(str) + ":" + g["snp_start"].astype(str) + ":"
        + g["snp_end"].astype(str) + ":" + g["ref"].astype(str) + ":"
        + g["alt"].astype(str)
    )
    return g[["SNP"] + RE_COLS + ["signed_score", "abs_score"]].sort_values("SNP")


if __name__ == "__main__":
    main()
