#!/usr/bin/env python
"""Step 1 — build the training matrices.

Methods, "Data sources and RE selection" and "Openness and expression".

    python pipeline/01_build_matrices.py --config config.yaml

Reads the raw openness, expression and motif-count files named in
``config.yaml``, applies the log transform and the variance filters, and
standardizes accessibility within each RE. Writes the matrices every later
step reads, so the selection happens exactly once.

Also writes ``re_std.tsv``: each RE's standard deviation of accessibility
across the 42 samples. Step 6 needs it to put a variant score back on the
openness scale.

Outputs in ``<out_dir>/``:
    openness_log2.tsv       RE x sample, log2(1 + openness), selected REs
    openness_z.tsv          the same, standardized within each RE  (= y)
    expression_log2.tsv     TF x sample, log2(1 + TPM), selected TFs
    binding_counts.tsv      RE x TF motif counts, selected REs and TFs
    tissue_expression.tsv   TF x tissue, replicates averaged
    re_std.tsv              per-RE standard deviation of openness
    selection_summary.tsv   what the filters kept
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica import data  # noqa: E402
from tica.config import Config, add_config_argument  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    args = parser.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.get("training.out_dir", "results/matrices"))
    out_dir.mkdir(parents=True, exist_ok=True)

    td = data.load_training_data(cfg)
    print(td, flush=True)

    td.atac.to_csv(out_dir / "openness_log2.tsv", sep="\t")
    td.atac_z.to_csv(out_dir / "openness_z.tsv", sep="\t")
    td.rna.to_csv(out_dir / "expression_log2.tsv", sep="\t")
    td.binding.to_csv(out_dir / "binding_counts.tsv", sep="\t")

    tissue_expr = data.tissue_mean_expression(td.rna)
    tissue_expr.to_csv(out_dir / "tissue_expression.tsv", sep="\t")

    # Per-RE standard deviation of openness, used by step 6 to put a variant
    # score back on the openness scale. Keyed by coordinate, because that is
    # how the per-chromosome delta files identify an RE.
    re_std = _re_std_table(cfg, td)
    re_std.to_csv(out_dir / "re_std.tsv", sep="\t", index=False)

    summary = pd.DataFrame(
        [
            {"quantity": "samples", "n": td.atac.shape[1]},
            {"quantity": "tissues", "n": len(set(td.tissues))},
            {"quantity": "REs kept", "n": td.atac.shape[0]},
            {"quantity": "TFs kept", "n": td.rna.shape[0]},
        ]
    )
    summary.to_csv(out_dir / "selection_summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))
    print(f"\nwritten to {out_dir.resolve()}")

    if td.atac.shape[0] != 11_229 or td.rna.shape[0] != 190:
        print(
            "\nNote: the published run kept 11,229 REs and 190 TFs. Different "
            "counts mean different inputs or variance cut-offs, not a bug.",
            flush=True,
        )


def _re_std_table(cfg, td) -> pd.DataFrame:
    """RE coordinates plus the SD of openness across samples.

    Matches the production ``prepare_re_std.py``: the standard deviation is
    taken on the **raw** openness values in the source file, over the same
    REs the model was fitted on.
    """
    raw = pd.read_csv(cfg.get_path("training.openness"), sep="\t",
                      comment="t", header=None)
    coords = raw.iloc[td.atac.index, :3].copy()
    coords.columns = ["re_chr", "re_start", "re_end"]
    coords["std"] = raw.iloc[td.atac.index, 3:].std(axis=1).to_numpy()
    return coords.reset_index(drop=True)


if __name__ == "__main__":
    main()
