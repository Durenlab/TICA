"""S01: per-tissue power covariates from GTEx v7 (the release behind the 48-tissue beta matrix, hg19).
  n_samples       : genotyped eQTL samples, mode over eGenes of minor_allele_count / (2 * maf)
  n_egenes        : eGenes with qval <= 0.05 (v7 egenes file)
  n_sig_pairs     : significant variant-gene pairs (v7 signif_variant_gene_pairs)
  median_abs_slope: median |slope| over the significant pairs
Output: results/tissue_covariates.tsv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

tissues = list(CTYPE_TO_TISSUE.values())
rows = []
for t in tissues:
    e = pd.read_csv(GTEX_V7 / f"{t}.v7.egenes.txt", sep="\t", usecols=["minor_allele_count", "maf", "qval"])
    n = (e.minor_allele_count / (2 * e.maf)).round()
    n = n[np.isfinite(n)]
    s = pd.read_csv(GTEX_V7 / f"{t}.v7.signif_variant_gene_pairs.txt", sep="\t", usecols=["slope"])
    rows.append({"tissue": t, "n_samples": int(n.mode().iloc[0]), "n_samples_max": int(n.max()),
                 "n_egenes": int((e.qval <= 0.05).sum()), "n_sig_pairs": len(s), "median_abs_slope": float(s.slope.abs().median())})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "tissue_covariates.tsv", sep="\t", index=False)
print("DONE")
