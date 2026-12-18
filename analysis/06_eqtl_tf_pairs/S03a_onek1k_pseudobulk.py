"""S03a: per-cell-type TF expression for TenK10K cell types from the OneK1K CELLxGENE h5ad (raw counts in X, Azimuth
'predicted.celltype.l2' labels = TenK10K cell-type names). Pseudobulk log2(CPM + 1) per cell type, all genes summed by
reading the CSR matrix in row chunks (h5py; nothing loaded whole).
Output: results/onek1k_pseudobulk_log2cpm_TFs.tsv (TF x cell type), results/onek1k_celltype_ncells.tsv"""
import sys
from pathlib import Path
import h5py, numpy as np, pandas as pd
import scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa

H5 = "${TICA_DATA}/zduren/1k1k/08984b3c-3189-4732-be22-62f1fe8f15a4.h5ad"
dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else x for x in a])
with h5py.File(H5, "r") as f:
    c = f["obs"]["predicted.celltype.l2"]; cats = dec(c["categories"][:]); codes = c["codes"][:]
    fn = f["var"]["feature_name"]
    genes = dec(fn["categories"][:])[fn["codes"][:]] if hasattr(fn, "keys") else dec(fn[:])
    nrow, ncol = f["X"].attrs["shape"]
    indptr = f["X"]["indptr"][:]
    S = np.zeros((len(cats), ncol))
    CH = 50_000
    for s in range(0, nrow, CH):
        e = min(s + CH, nrow); a, b = indptr[s], indptr[e]
        X = sp.csr_matrix((f["X"]["data"][a:b], f["X"]["indices"][a:b], indptr[s:e + 1] - a), shape=(e - s, ncol))
        cc = codes[s:e]; okc = cc >= 0
        G = sp.csr_matrix((np.ones(okc.sum()), (cc[okc], np.flatnonzero(okc))), shape=(len(cats), e - s))
        S += (G @ X).toarray()
        print(s, flush=True)
lib = S.sum(1, keepdims=True)
cpm = pd.DataFrame(np.log2(S / np.where(lib > 0, lib, 1) * 1e6 + 1), index=[x.replace(" ", "_") for x in cats], columns=genes).T
cpm = cpm.groupby(level=0).max()
tfs = pd.read_csv(RNA_BASE / "TFs_col2_688TFs.txt", sep="\t", header=None)[0].dropna().astype(str)
cpm.loc[cpm.index.isin(set(tfs))].to_csv(RES / "onek1k_pseudobulk_log2cpm_TFs.tsv", sep="\t")
pd.Series(np.bincount(codes[codes >= 0], minlength=len(cats)), index=cats).to_csv(RES / "onek1k_celltype_ncells.tsv", sep="\t")
print("DONE")
