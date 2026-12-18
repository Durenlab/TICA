#!/usr/bin/env python
"""Step 8 — assign each variant to the TF it most plausibly acts through.

Methods, "TF mapping score and variant-to-TF assignment".

    python pipeline/08_map_variants_to_tf.py --config config.yaml \
        --delta delta_chr1.bed --out mapping_chr1.tsv

The mapping score is ``|delta motif count| x S_i``. A variant is assigned to
the argmax TF, and only when that maximum is positive and attained by exactly
one TF; otherwise it stays unassigned.

This is **not** the variant's predicted effect on accessibility. dO (step 6)
says how much the allele changes openness; the mapping score says through
which factor.

Genome-wide this runs per chromosome as a Slurm array — see
``pipeline/slurm/map_variants.sbatch``.

Input ``--delta`` is the per-variant motif-count change written by step 6:
RE chrom/start/end, variant chrom/start/end/ref/alt, then one signed
alternative-minus-reference count per TF, in the TF order of the model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import mapping  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402

RE_COLS = ["re_chr", "re_start", "re_end"]
VAR_COLS = ["chr", "start", "end", "ref", "alt"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--delta", required=True, help="delta_chr*.bed from step 6")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", choices=["tica_p", "tica_h"], default="tica_h")
    parser.add_argument(
        "--tissue",
        default="sum",
        help="'sum' (the manuscript's score) or one tissue name",
    )
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("model.out_dir", "results/models"))

    # S_i: the ABSOLUTE per-tissue impacts, summed over tissues
    abl_path = out_dir / f"{args.model}_ablation_abs_impact_TF_by_tissue.tsv"
    if not abl_path.exists():
        sys.exit(f"{abl_path} not found — run step 7 first")
    abl = pd.read_csv(abl_path, sep="\t", index_col=0)
    tf_names = list(abl.index.astype(str))

    delta = pd.read_csv(
        args.delta,
        sep="\t",
        header=None,
        names=RE_COLS + VAR_COLS + tf_names,
    )
    delta["SNP"] = (
        delta["chr"].astype(str).str.replace("chr", "", regex=False)
        + ":" + delta["start"].astype(str)
        + ":" + delta["end"].astype(str)
        + ":" + delta["ref"].astype(str)
        + ":" + delta["alt"].astype(str)
    )
    print(f"{len(delta):,} RE-variant rows from {args.delta}", flush=True)

    variants, signed_delta = mapping.collapse_variant_records(
        delta, RE_COLS, tf_names
    )
    print(f"{len(variants):,} distinct variants", flush=True)

    weights = mapping.ablation_weights(abl, tf_names, tissue=args.tissue)
    assigned = mapping.assign_tf(variants, signed_delta, weights, tf_names)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    assigned.to_csv(args.out, sep="\t", index=False)

    n_ok = int(assigned["TF_tica"].notna().sum())
    print(
        f"assigned {n_ok:,} of {len(assigned):,} variants "
        f"({100 * n_ok / max(len(assigned), 1):.1f}%) -> {args.out}"
    )


if __name__ == "__main__":
    main()
