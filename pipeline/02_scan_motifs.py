#!/usr/bin/env python
"""Step 2 — motif scanning: the RE x TF binding matrix.

Methods, "TF binding through motif scanning".

    python pipeline/02_scan_motifs.py --config config.yaml \
        --bed REs_500bp.bed --out binding_counts.tsv

Extracts each RE's sequence, scans it with HOMER, and counts motif
occurrences per TF:

1. ``bedtools getfasta`` on the 500-bp REs;
2. ``findMotifs.pl <fasta> fasta <outdir> -find <motifs>`` — FASTA mode,
   which scans the given sequences rather than looking for enrichment;
3. an occurrence is recorded when its log-odds score passes the
   motif-specific threshold in the HOMER motif file; both strands are
   scanned and overlapping occurrences are counted separately;
4. motifs are mapped to TFs through the curated motif-TF table, and a TF's
   binding score in an RE is the **sum of occurrence counts over all motifs
   mapped to that TF**.

Because TFs can share mapped motifs, two TFs may end up with identical
motif-count profiles. That is expected and is why coefficients are
interpreted at the level of terms, not single factors.

The same function scores a variant's altered sequence in step 6, so both
alleles go through an identical scan.

> Provenance note: the published binding matrix was produced by an earlier
> run of this procedure whose driver script is not preserved in the project
> tree. This implements the Methods description; counts should match, but
> if you are reproducing published numbers exactly, prefer the released
> matrix over a fresh scan.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tica.config import Config, add_config_argument  # noqa: E402


def extract_sequences(bed: Path, fasta: Path, out_fa: Path) -> None:
    """bedtools getfasta, naming each sequence ``chrom:start-end``."""
    cmd = ["bedtools", "getfasta", "-fi", str(fasta), "-bed", str(bed), "-fo", str(out_fa)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_homer(fa: Path, motif_file: Path, homer_bin: Path | None, out_tsv: Path) -> None:
    """findMotifs.pl in FASTA mode with -find; writes HOMER's hit table."""
    exe = str(homer_bin / "findMotifs.pl") if homer_bin else "findMotifs.pl"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [exe, str(fa), "fasta", tmp, "-find", str(motif_file)]
        print(" ".join(cmd), flush=True)
        with open(out_tsv, "w") as fh:
            subprocess.run(cmd, check=True, stdout=fh)


def count_per_tf(hits_tsv: Path, motif_tf: dict[str, str]) -> pd.DataFrame:
    """Collapse HOMER hits to an RE x TF count matrix.

    HOMER's ``-find`` output has one row per occurrence, with the sequence id
    in column 1 and the motif name in column 4. Every occurrence counts,
    including overlapping ones and both strands.
    """
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unmapped: set[str] = set()
    with open(hits_tsv) as fh:
        header = fh.readline()
        if not header.lower().startswith("fasta"):
            fh.seek(0)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            seq_id, motif = parts[0], parts[3]
            tf = motif_tf.get(motif)
            if tf is None:
                unmapped.add(motif)
                continue
            counts[seq_id][tf] += 1
    if unmapped:
        print(f"{len(unmapped)} motif names had no TF mapping and were skipped", flush=True)
    return pd.DataFrame.from_dict(counts, orient="index").fillna(0).astype(int)


def load_motif_tf(path: Path) -> dict[str, str]:
    """Curated motif -> TF table: two columns, motif name then gene symbol."""
    table = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1],
                        names=["motif", "tf"], dtype=str)
    return dict(zip(table["motif"].str.strip(), table["tf"].str.strip()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--bed", required=True, help="500-bp RE intervals")
    parser.add_argument("--out", required=True, help="RE x TF count matrix")
    parser.add_argument("--keep-hits", help="also keep the raw HOMER hit table")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    fasta = cfg.get_path("genome.fasta")
    motif_file = cfg.get_path("genome.motif_file")
    motif_tf = load_motif_tf(cfg.get_path("genome.motif_tf_table"))
    homer_bin = Path(cfg.get("genome.homer_bin")) if cfg.get("genome.homer_bin") else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "re.fa"
        hits = Path(args.keep_hits) if args.keep_hits else Path(tmp) / "hits.tsv"
        extract_sequences(Path(args.bed), fasta, fa)
        run_homer(fa, motif_file, homer_bin, hits)
        matrix = count_per_tf(hits, motif_tf)

    matrix.to_csv(out, sep="\t", index_label="re")
    print(f"{matrix.shape[0]:,} REs x {matrix.shape[1]:,} TFs -> {out}")


if __name__ == "__main__":
    main()
