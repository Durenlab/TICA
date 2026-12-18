"""Build the toy dataset shipped in ``example/data``.

The toy data are **simulated**, not a subsample of ENCODE: no primary data
are redistributed here. They have the same structure and scale as the real
training matrices, just much smaller, so the pipeline can be exercised end to
end on a laptop in a couple of minutes.

    real                                toy
    ---------------------------------   --------------------------------
    11,229 REs x 42 samples / 23 tis.   400 REs x 12 samples / 6 tissues
    190 TFs                             20 TFs
    17,955 pairs, 461,760 triples       190 pairs, 1,140 triples

A known regulatory signal is planted: accessibility is generated from a
sparse set of true single, pair and triple effects, so a correctly wired
pipeline recovers them and the demo has something to report. Re-running this
script reproduces ``example/data`` exactly (seed 20261217).

    python make_toy_data.py
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261217
N_TF = 20
N_RE = 400
N_TISSUE = 6
REPS = 2                      # samples per tissue
N_SAMPLE = N_TISSUE * REPS
N_TRUE_SINGLE, N_TRUE_PAIR, N_TRUE_TRIPLE = 3, 5, 4
NOISE_SD = 0.45

OUT = Path(__file__).resolve().parent / "data"


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    tf_names = [f"TF{i:02d}" for i in range(N_TF)]
    tissues = [f"Tissue{t + 1}" for t in range(N_TISSUE)]
    samples = [f"{t}_rep{r + 1}" for t in tissues for r in range(REPS)]

    # --- TF expression: tissue-specific, with replicate noise, as TPM ------
    tissue_level = rng.lognormal(mean=2.0, sigma=1.1, size=(N_TF, N_TISSUE))
    # make a few TFs sharply tissue-restricted, like real context factors
    for i in rng.choice(N_TF, size=6, replace=False):
        off = rng.choice(N_TISSUE, size=N_TISSUE - 2, replace=False)
        tissue_level[i, off] *= 0.02
    tpm = np.repeat(tissue_level, REPS, axis=1)
    tpm *= rng.lognormal(mean=0.0, sigma=0.15, size=tpm.shape)

    # --- motif counts: sparse, over-dispersed, like a HOMER scan -----------
    binding = rng.poisson(lam=rng.gamma(0.6, 1.4, size=(N_RE, N_TF)))

    # --- features ---------------------------------------------------------
    expr = np.log2(tpm + 1)
    pairs = np.asarray(list(itertools.combinations(range(N_TF), 2)), dtype=int)
    triples = np.asarray(list(itertools.combinations(range(N_TF), 3)), dtype=int)

    pair_expr = np.sqrt(expr[pairs[:, 0]] * expr[pairs[:, 1]])
    triple_expr = np.cbrt(
        expr[triples[:, 0]] * expr[triples[:, 1]] * expr[triples[:, 2]]
    )
    pair_bind = (binding[:, pairs[:, 0]] + binding[:, pairs[:, 1]]) / 2.0
    triple_bind = (
        binding[:, triples[:, 0]]
        + binding[:, triples[:, 1]]
        + binding[:, triples[:, 2]]
    ) / 3.0

    expr_all = np.vstack([expr, pair_expr, triple_expr])
    expr_z = (expr_all - expr_all.mean(1, keepdims=True)) / (
        expr_all.std(1, ddof=1, keepdims=True) + 1e-8
    )
    bind_all = np.hstack([binding, pair_bind, triple_bind])

    # --- plant a sparse ground truth and generate accessibility -----------
    n_term = expr_all.shape[0]
    beta = np.zeros(n_term)
    s0, p0, t0 = 0, N_TF, N_TF + len(pairs)
    true_single = rng.choice(N_TF, N_TRUE_SINGLE, replace=False)
    true_pair = rng.choice(len(pairs), N_TRUE_PAIR, replace=False)
    true_triple = rng.choice(len(triples), N_TRUE_TRIPLE, replace=False)
    beta[s0 + true_single] = rng.normal(0, 0.30, N_TRUE_SINGLE)
    beta[p0 + true_pair] = rng.normal(0, 0.22, N_TRUE_PAIR)
    beta[t0 + true_triple] = rng.normal(0, 0.18, N_TRUE_TRIPLE)

    y = bind_all @ (beta[:, None] * expr_z)                 # (n_re, n_sample)
    y = (y - y.mean(1, keepdims=True)) / (y.std(1, ddof=1, keepdims=True) + 1e-8)
    y = y + rng.normal(0, NOISE_SD, y.shape)

    # back to an openness-like scale: per-RE mean and SD, then undo log2
    re_mean = rng.uniform(1.0, 4.0, N_RE)[:, None]
    re_sd = rng.uniform(0.4, 1.6, N_RE)[:, None]
    openness = np.maximum(2 ** (re_mean + re_sd * y) - 1, 0.0)

    # --- REs on a toy chromosome -----------------------------------------
    starts = np.sort(rng.choice(np.arange(10_000, 4_000_000, 1_000), N_RE, False))
    re_bed = pd.DataFrame(
        {"chrom": "chrT", "start": starts, "end": starts + 500}
    )

    # --- write -----------------------------------------------------------
    pd.concat(
        [re_bed, pd.DataFrame(np.round(openness, 4))], axis=1
    ).to_csv(OUT / "openness.bed", sep="\t", header=False, index=False)

    pd.DataFrame(np.round(tpm, 4), index=tf_names).to_csv(
        OUT / "expression.txt", sep="\t", header=False
    )
    pd.Series(samples).to_csv(OUT / "samples.txt", sep="\t", header=False, index=False)
    pd.Series(tf_names).to_csv(OUT / "tf_catalog.txt", sep="\t", header=False, index=False)
    pd.DataFrame(binding, columns=tf_names).to_csv(
        OUT / "binding_counts.tsv", sep="\t", index_label="re_index"
    )

    # --- toy variants: a motif-count change in a random RE ----------------
    n_var = 150
    re_of_var = rng.choice(N_RE, n_var)
    delta = np.zeros((n_var, N_TF), dtype=int)
    for v in range(n_var):
        tf = rng.choice(N_TF, rng.integers(1, 3), replace=False)
        delta[v, tf] = rng.choice([-1, 1], len(tf))
    var = pd.DataFrame(
        {
            "SNP": [
                f"T:{starts[r] + 100}:{starts[r] + 101}:A:G" for r in re_of_var
            ],
            "re_index": re_of_var,
        }
    )
    pd.concat([var, pd.DataFrame(delta, columns=tf_names)], axis=1).to_csv(
        OUT / "variant_binding_delta.tsv", sep="\t", index=False
    )

    # the same variants in the per-chromosome delta format step 6 reads:
    # RE chrom/start/end, variant chrom/start/end/ref/alt, then one signed
    # alternative-minus-reference motif count per TF, no header
    delta_bed = pd.DataFrame(
        {
            "re_chr": "chrT",
            "re_start": starts[re_of_var],
            "re_end": starts[re_of_var] + 500,
            "snp_chr": "chrT",
            "snp_start": starts[re_of_var] + 100,
            "snp_end": starts[re_of_var] + 101,
            "ref": "A",
            "alt": "G",
        }
    )
    pd.concat([delta_bed, pd.DataFrame(delta, columns=tf_names)], axis=1).to_csv(
        OUT / "variant_delta.bed", sep="\t", header=False, index=False
    )

    truth = pd.DataFrame(
        {
            "term": (
                [tf_names[i] for i in true_single]
                + [f"{tf_names[a]}_{tf_names[b]}" for a, b in pairs[true_pair]]
                + [
                    f"{tf_names[a]}_{tf_names[b]}_{tf_names[c]}"
                    for a, b, c in triples[true_triple]
                ]
            ),
            "order": ["single"] * N_TRUE_SINGLE
            + ["pair"] * N_TRUE_PAIR
            + ["triple"] * N_TRUE_TRIPLE,
            "beta": np.concatenate(
                [
                    beta[s0 + true_single],
                    beta[p0 + true_pair],
                    beta[t0 + true_triple],
                ]
            ).round(4),
        }
    )
    truth.to_csv(OUT / "ground_truth_terms.tsv", sep="\t", index=False)

    print(f"wrote toy dataset to {OUT}")
    print(f"  {N_RE} REs x {N_SAMPLE} samples ({N_TISSUE} tissues), {N_TF} TFs")
    print(f"  {len(pairs)} pairs, {len(triples)} triples, {n_var} variants")
    print(f"  {len(truth)} planted true terms -> ground_truth_terms.tsv")


if __name__ == "__main__":
    main()
