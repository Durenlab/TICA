"""S03b <CELL>: pull TenK10K sc-eQTL (SAIGE-QTL, 1 Mb cis, all variant-gene tests; hg38) rows for the mapped 639k-universe
SNPs. Our hg19 SNVs are lifted to hg38 with the UCSC chain (chain reader copied from
1029_figure_revision/scripts/caqtl_tenk10k_fig6ab.py). MarkerID chr:pos:A1:A2 with BETA for Allele2: sign = +1 if A1:A2 is
our ref:alt (alleles complemented on '-' chains), -1 if swapped, so BETA*sign is the effect of our ALT allele (as GTEx).
Output: results/cache/tenk10k_<CELL>.tsv.gz (SNP hg19 key, gene, beta_alt, se, p)"""
import gzip, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

CELL = sys.argv[1]
SRC = Path(f"${TICA_DATA}/Lixin/REGA/REGA_revision/datasets/TenK10K_eQTL/input/zenodo_18221260/common_1Mb/{CELL}_common_all_cis_raw_pvalues_1000000bp.tsv.gz")
CHAIN = Path("${TICA_PALMETTO}/AlphaGenome/hg19ToHg38.over.chain.gz")


def read_chain(path):
    chains, cur = [], None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            w = line.split()
            if not w: continue
            if w[0] == "chain":
                cur = dict(score=float(w[1]), t=w[2], t_start=int(w[5]), t_end=int(w[6]), q=w[7], q_size=int(w[8]),
                           q_strand=w[9], q_start=int(w[10]), b_t=[], b_q=[], b_len=[])
                chains.append(cur); tp, qp = cur["t_start"], cur["q_start"]
            else:
                n = int(w[0]); cur["b_t"].append(tp); cur["b_q"].append(qp); cur["b_len"].append(n)
                if len(w) == 3: tp += n + int(w[1]); qp += n + int(w[2])
    chains.sort(key=lambda c: -c["score"])
    return chains


def liftover(chrom, pos1, chains):
    chrom = np.asarray(chrom, object); p0 = np.asarray(pos1, np.int64) - 1
    out_c = np.full(len(p0), None, object); out_p = np.full(len(p0), -1, np.int64); out_s = np.full(len(p0), "", object)
    by_chr = {c: np.flatnonzero(chrom == c) for c in np.unique(chrom)}
    for ch in chains:
        idx = by_chr.get(ch["t"].removeprefix("chr"))
        if idx is None or not len(idx): continue
        sub = idx[(out_p[idx] < 0) & (p0[idx] >= ch["t_start"]) & (p0[idx] < ch["t_end"])]
        if not len(sub): continue
        bt, bq, bl = (np.asarray(ch[k]) for k in ("b_t", "b_q", "b_len"))
        k = np.searchsorted(bt, p0[sub], side="right") - 1
        ok = (k >= 0) & (p0[sub] < bt[np.maximum(k, 0)] + bl[np.maximum(k, 0)])
        sub, k = sub[ok], k[ok]
        q = bq[k] + (p0[sub] - bt[k])
        if ch["q_strand"] == "-": q = ch["q_size"] - q - 1
        out_c[sub] = ch["q"].removeprefix("chr"); out_p[sub] = q + 1; out_s[sub] = ch["q_strand"]
    return out_c, out_p, out_s


mp = pd.read_csv(MAPPING, sep="\t", usecols=["SNP", "TF_tri_sum"]).dropna(subset=["TF_tri_sum"])
mp = mp[mp.SNP.isin(set(pd.read_csv(UNIVERSE, sep="\t").SNP))]
p = mp.SNP.str.split(":", expand=True); p.columns = ["chr", "s0", "pos", "ref", "alt"]
p["SNP"] = mp.SNP.to_numpy()
p = p[(p.ref.str.len() == 1) & (p.alt.str.len() == 1)]
c38, p38, s38 = liftover(p.chr.to_numpy(), p.pos.astype(int).to_numpy(), read_chain(CHAIN))
ok = p38 > 0; p = p[ok].copy(); p["c38"], p["p38"], p["s38"] = c38[ok], p38[ok], s38[ok]
COMP = str.maketrans("ACGT", "TGCA")
ref = np.where(p.s38 == "-", p.ref.str.translate(COMP), p.ref); alt = np.where(p.s38 == "-", p.alt.str.translate(COMP), p.alt)
base = p.c38.astype(str) + ":" + p.p38.astype(str) + ":"
lk = pd.concat([pd.DataFrame({"MarkerID": (base + ref + ":" + alt).to_numpy(), "SNP": p.SNP.to_numpy(), "sign": 1}),
                pd.DataFrame({"MarkerID": (base + alt + ":" + ref).to_numpy(), "SNP": p.SNP.to_numpy(), "sign": -1})])
lk = lk.drop_duplicates("MarkerID").set_index("MarkerID")
print(CELL, "SNVs", len(mp), "lifted", int(ok.sum()), flush=True)
out = []
for i, ch in enumerate(pd.read_csv(SRC, sep="\t", usecols=["MarkerID", "BETA", "SE", "p.value", "gene"], chunksize=5_000_000,
                                   dtype={"MarkerID": str, "gene": str})):
    ch = ch[ch.MarkerID.isin(lk.index)]
    if len(ch):
        j = lk.loc[ch.MarkerID]
        out.append(pd.DataFrame({"SNP": j.SNP.to_numpy(), "gene": ch.gene.to_numpy(), "beta_alt": ch.BETA.to_numpy() * j.sign.to_numpy(),
                                 "se": ch.SE.to_numpy(), "p": ch["p.value"].to_numpy()}))
    print(i, flush=True)
O = pd.concat(out, ignore_index=True)
O.to_csv(CACHE / f"tenk10k_{CELL}.tsv.gz", sep="\t", index=False)
print(CELL, "rows", len(O), "SNPs", O.SNP.nunique(), "DONE")
