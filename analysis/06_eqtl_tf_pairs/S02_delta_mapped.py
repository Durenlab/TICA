"""S02: ALT-minus-REF motif-hit delta (190 TFs) for the mapped 639k-universe SNPs, same reduction as mapping_lib.py
(duplicate (RE, SNP) rows averaged; per TF the largest-|delta| value over the SNP's REs). Code copied from mapping_lib.py
(not imported, so nothing is written into the source folder).
Output: results/cache/delta_mapped.npz (snp keys 'chr:start0:end:ref:alt', TFs, D float32)"""
import subprocess, sys
from io import StringIO
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

TFS190 = pd.read_csv(TF_ORDER, sep="\t", header=None).iloc[0].astype(str).str.strip().tolist()
RE = ["re_chr", "re_start", "re_end"]
mp = pd.read_csv(MAPPING, sep="\t", usecols=["SNP", "TF_tri_sum"]).dropna(subset=["TF_tri_sum"])
mp = mp[mp.SNP.isin(set(pd.read_csv(UNIVERSE, sep="\t").SNP))]
mp["chr"] = mp.SNP.str.split(":").str[0]
print("mapped universe SNPs", len(mp), flush=True)
out_s, out_d = [], []
for c, g in mp.groupby("chr"):
    keys = set(g.SNP)
    pos = "\n".join(sorted({k.split(":")[1] for k in keys}))
    txt = subprocess.run(["awk", "-F", "\t", "NR==FNR{p[$1]; next} ($5 in p)", "/dev/stdin", str(DELTA_DIR / f"delta_chr{c}.bed")],
                         input=pos, capture_output=True, text=True, check=True).stdout
    names = RE + KEYS + TFS190
    d = pd.read_csv(StringIO(txt), sep="\t", header=None, names=names,
                    dtype={**{x: str for x in RE + KEYS}, **{t: np.int16 for t in TFS190}})
    d["SNP"] = d["chr"].str.replace("chr", "", regex=False) + ":" + d.start + ":" + d.end + ":" + d.ref + ":" + d.alt
    d = d[d.SNP.isin(keys)]
    gm = d.groupby(RE + ["SNP"], sort=False)[TFS190].mean().reset_index(level=RE, drop=True)
    gmax = gm.groupby(level=0, sort=True).max(); gmin = gm.groupby(level=0, sort=True).min()
    D = np.where(np.abs(gmin.to_numpy()) > np.abs(gmax.to_numpy()), gmin.to_numpy(), gmax.to_numpy()).astype(np.float32)
    out_s.append(gmax.index.to_numpy()); out_d.append(D)
    print(c, len(keys), "found", len(gmax), flush=True)
np.savez(CACHE / "delta_mapped.npz", snp=np.concatenate(out_s), TFs=np.array(TFS190), D=np.vstack(out_d))
print("DONE")
