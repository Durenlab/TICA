"""L01 (2026-11-24): recompute TICA per-RE RMSE on the log2 scale.

Why: TICA-P/TICA-H per-RE RMSE in the manuscript (Fig 2b, 3a, Supp 2-5) was computed on per-RE z-scored ATAC
(atac_hv_z / atac_midvar_z), while BIRD/Ropen RMSE was on log2(x+1) (BIRD_true). Fig 2b therefore mixes units.
This script back-transforms TICA predictions to log2 and recomputes RMSE. It writes ONLY to RMSE_log2_recompute_1124/;
no manuscript figure is replaced.

Back-transform variants  (PRIMARY = B; see 2026-11-24 note at the end of this docstring)
  A  fold_train : per held-out tissue t, pred_log = pred_z * sd_train + mean_train, with mean/sd (ddof=1) of the log
                  truth over the training samples of that fold (same convention as functions.tissue_pcc_ravel_and_pcc2_by_topk,
                  i.e. the manuscript PCC2). For the "unseen RE, seen tissue" setting (model trained on all 42 samples)
                  the training set is all samples.
  B  full_inv   : exact inverse of the z-scoring (mean/sd over all 42 samples; ddof detected from the data).
  C  bird_truth : variant A, but using BIRD_true (the matrix BIRD/Ropen were scored on) as truth and for mean/sd.
                  Only for seen REs (BIRD has only the 11,229 HV REs), and only if shapes match.
RMSE is always computed against the real log truth matrix (not a back-transformed z truth).

2026-11-24 run 1 (job 9157463): BIRD_true == atac_hv_log exactly, so C == A. A dropped TICA-P per-RE PCC 0.25 -> 0.05:
the z target used full-sample mean/sd (ddof=1), so fold-specific train stats add a held-out-tissue-dependent offset
anti-correlated with the truth. B (exact inverse of the z-scoring) is the correct transform and is used for all figures.
A figures from run 1 are kept in figures/variantA_fold_train_NOT_USED/.
"""
import inspect, json, pickle, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
import numpy as np
import pandas as pd
import seaborn as sns  # noqa  (used by exec'd notebook code)
from matplotlib.patches import Patch  # noqa
from scipy import stats  # noqa
from scipy.stats import ttest_rel  # noqa

ROOT = Path("${TICA_WORK}")
S1 = ROOT / "Section1_Predictions"
OUT = ROOT / "RMSE_log2_recompute_1124"; FIG = OUT / "figures"; TAB = OUT / "tables"
sys.path.insert(0, str(S1))
import functions as func  # noqa: E402

LOG = {}
def note(k, v):
    LOG[k] = v; print(k, "=>", v, flush=True)

# ------------------------------------------------------------------ data
with open(S1 / "atac_prediction_collection.pkl", "rb") as f:
    d = pickle.load(f)
note("collection_keys", sorted(d.keys()))
def arr(x):
    return x.to_numpy(dtype=np.float64) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=np.float64)
def idx(x):
    return x.index if isinstance(x, pd.DataFrame) else pd.RangeIndex(len(x))

hv_z, hv_log = d["atac_hv_z"], d["atac_hv_log"]
mv_z, mv_log = d["atac_midvar_z"], d["atac_midvar_log"]
ctype = d["ctype"]
note("shapes", {k: list(np.shape(d[k])) for k in ["atac_hv_z", "atac_hv_log", "atac_midvar_z", "atac_midvar_log"]})
note("ctype_type", f"{type(ctype).__name__} len={len(ctype)}")

# tissue -> column indices
if isinstance(ctype, dict):
    folds = {}
    for k, v in ctype.items():
        v = np.asarray(v)
        folds[k] = np.where(v)[0] if v.dtype == bool else v.astype(int)
else:
    lab = np.asarray(list(ctype))
    folds = {t: np.where(lab == t)[0] for t in pd.unique(lab)}
nS = np.shape(hv_z)[1]
allc = np.sort(np.concatenate(list(folds.values())))
note("folds", {"n_tissues": len(folds), "n_cols_covered": int(len(allc)), "n_samples": int(nS),
               "partition_ok": bool(len(allc) == nS and np.array_equal(allc, np.arange(nS)))})
assert len(allc) == nS and np.array_equal(allc, np.arange(nS)), "ctype does not partition the sample columns"

# ddof check: is z = (log - mean)/sd over all samples?
def zcheck(z, lg, nrow=20000):
    Z, L = arr(z)[:nrow], arr(lg)[:nrow]
    out = {}
    for dd in (0, 1):
        zz = (L - L.mean(1, keepdims=True)) / (L.std(1, ddof=dd, keepdims=True) + 1e-10)
        out[f"ddof{dd}_maxabs"] = float(np.nanmax(np.abs(zz - Z)))
    return out
zc_hv, zc_mv = zcheck(hv_z, hv_log), zcheck(mv_z, mv_log)
note("zscore_check_hv", zc_hv); note("zscore_check_midvar", zc_mv)
DDOF = 0 if zc_hv["ddof0_maxabs"] <= zc_hv["ddof1_maxabs"] else 1
note("full_inverse_ddof", DDOF)

def back_fold(pred_z, lg, train_all=False):
    P, L = arr(pred_z), arr(lg)
    out = np.empty_like(P)
    if train_all:
        m, s = L.mean(1, keepdims=True), L.std(1, ddof=1, keepdims=True) + 1e-10
        return P * s + m
    for t, cols in folds.items():
        tr = np.ones(nS, bool); tr[cols] = False
        m = L[:, tr].mean(1, keepdims=True); s = L[:, tr].std(1, ddof=1, keepdims=True) + 1e-10
        out[:, cols] = P[:, cols] * s + m
    return out

def back_full(pred_z, lg):
    P, L = arr(pred_z), arr(lg)
    return P * (L.std(1, ddof=DDOF, keepdims=True) + 1e-10) + L.mean(1, keepdims=True)

def metrics(pred, truth, index):
    return func.calculate_rowwise_metrics(pd.DataFrame(np.asarray(truth, np.float64), index=index),
                                          pd.DataFrame(np.asarray(pred, np.float64), index=index))

# BIRD / Ropen
with open(S1 / "Ropen_BIRD_predictions_new_Ropen.pkl", "rb") as f:
    b = pickle.load(f)
bird_true = b["BIRD_true"]
note("bird_shapes", {k: list(np.shape(b[k])) for k in ["BIRD_pred", "BIRD_true", "Ropen_pred"]})
same_shape = tuple(np.shape(bird_true)) == tuple(np.shape(hv_log))
bt_cmp = {"same_shape_as_atac_hv_log": bool(same_shape)}
if same_shape:
    BT, HL = arr(bird_true), arr(hv_log)
    bt_cmp["max_abs_diff_vs_atac_hv_log"] = float(np.nanmax(np.abs(BT - HL)))
    bt_cmp["median_rowwise_pcc_vs_atac_hv_log"] = float(np.nanmedian(
        func.calculate_rowwise_metrics(pd.DataFrame(BT), pd.DataFrame(HL))["pcc"]))
    bt_cmp["mean_BIRD_true"], bt_cmp["mean_atac_hv_log"] = float(np.nanmean(BT)), float(np.nanmean(HL))
    bt_cmp["mean_rowSD_BIRD_true"] = float(np.nanmean(BT.std(1, ddof=1)))
    bt_cmp["mean_rowSD_atac_hv_log"] = float(np.nanmean(HL.std(1, ddof=1)))
    if isinstance(bird_true, pd.DataFrame) and isinstance(hv_log, pd.DataFrame):
        bt_cmp["index_equal"] = bool(bird_true.index.equals(hv_log.index))
note("BIRD_true_vs_atac_hv_log", bt_cmp)
bird_idx = idx(bird_true)
bird = metrics(arr(b["BIRD_pred"]), arr(bird_true), bird_idx)
ropen = metrics(arr(b["Ropen_pred"]), arr(bird_true), bird_idx)
del b

# ------------------------------------------------------------------ TICA metrics
KEYS = {("TICA-P", "seen_RE_unseen_tissue"): "atac_p_pair_seen_RE_unseen_tissue",
        ("TICA-H", "seen_RE_unseen_tissue"): "atac_p_tri_seen_RE_unseen_tissue",
        ("TICA-P", "unseen_RE_seen_tissue"): "atac_p_pair_unseen_RE_seen_tissue",
        ("TICA-H", "unseen_RE_seen_tissue"): "atac_p_triple_unseen_RE_seen_tissue",
        ("TICA-P", "unseen_RE_unseen_tissue"): "atac_p_pair_unseen_tissue_unseen_RE",
        ("TICA-H", "unseen_RE_unseen_tissue"): "atac_p_triple_unseen_tissue_unseen_RE"}
R = {}  # (model, cond, variant) -> df(pcc, rmse)
for (model, cond), key in KEYS.items():
    seen = cond.startswith("seen_RE")
    Z, LG = (hv_z, hv_log) if seen else (mv_z, mv_log)
    ix = idx(Z)
    pz = d[key]
    R[(model, cond, "z_original")] = metrics(arr(pz), arr(Z), ix)
    train_all = cond == "unseen_RE_seen_tissue"
    R[(model, cond, "log2_A_fold_train")] = metrics(back_fold(pz, LG, train_all), arr(LG), ix)
    if not train_all:
        R[(model, cond, "log2_B_full_inverse")] = metrics(back_full(pz, LG), arr(LG), ix)
    if seen and same_shape:
        R[(model, cond, "log2_C_BIRD_truth")] = metrics(back_fold(pz, bird_true), arr(bird_true), bird_idx)
    print("done", model, cond, flush=True)
del d

for (model, cond, var), df in R.items():
    df.to_csv(TAB / f"per_RE_{model.replace('-', '')}_{cond}_{var}.tsv.gz", sep="\t", compression="gzip")
bird.to_csv(TAB / "per_RE_BIRD_log2.tsv.gz", sep="\t", compression="gzip")
ropen.to_csv(TAB / "per_RE_Ropen_log2.tsv.gz", sep="\t", compression="gzip")

# ------------------------------------------------------------------ summary table
def iqr_keep(x, k=1.75):
    q1, q3 = np.nanpercentile(x, [25, 75]); return x <= q3 + k * (q3 - q1)
rows = []
def summ(label, cond, var, df, top=None):
    t = df if top is None else df.iloc[:top]
    r = t["rmse"].to_numpy(); p = t["pcc"].to_numpy()
    ok = np.isfinite(r); keep = ok & iqr_keep(np.where(ok, r, np.nan))
    rows.append({"model": label, "setting": cond, "scale_variant": var, "subset": "all" if top is None else f"top{top//1000}k",
                 "n_RE": int(ok.sum()), "mean_RMSE": np.nanmean(r), "median_RMSE": np.nanmedian(r),
                 "mean_RMSE_after_IQR1.75": np.nanmean(r[keep]), "n_after_IQR1.75": int(keep.sum()),
                 "mean_PCC": np.nanmean(p), "median_PCC": np.nanmedian(p)})
for (model, cond, var), df in R.items():
    summ(model, cond, var, df, None if cond.startswith("seen") else 100000)
summ("BIRD", "seen_RE_unseen_tissue", "log2 (BIRD_true)", bird)
summ("Ropen", "seen_RE_unseen_tissue", "log2 (BIRD_true)", ropen)
S = pd.DataFrame(rows)
S.to_csv(TAB / "summary_rmse_z_vs_log2.tsv", sep="\t", index=False)
print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

# 5 variance bins of 100k (Supp 5 style) for unseen REs
brows = []
for (model, cond, var), df in R.items():
    if cond.startswith("seen"): continue
    for i in range(5):
        t = df.iloc[i * 100000:(i + 1) * 100000]
        brows.append({"model": model, "setting": cond, "scale_variant": var, "bin": f"{i*100}k-{(i+1)*100}k",
                      "mean_RMSE": t.rmse.mean(), "median_RMSE": t.rmse.median(), "mean_PCC": t.pcc.mean()})
pd.DataFrame(brows).to_csv(TAB / "unseen_RE_bins_rmse_z_vs_log2.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ figures (log2 versions; new files only)
def relabel(src, reps):
    for a, b_ in reps:
        assert a in src, a
        src = src.replace(a, b_)
    return src
exec(compile(relabel(inspect.getsource(func.plot_metric_box_compare),
                     [('"Pair"', '"TICA-P"'), ('"Triple"', '"TICA-H"'), ("Pair vs Triple", "TICA-P vs TICA-H")]),
             "box_relabel", "exec"), func.__dict__)
func._pretty_title_from_name = lambda name: name
nb = json.loads((ROOT / "New_Section2_Pair_Model/0917_plot_pcc.ipynb").read_text())
c7, c10 = "".join(nb["cells"][7]["source"]), "".join(nb["cells"][10]["source"])
exec(compile(relabel(c7, [('"Pair"', '"TICA-P"'), ("Pair vs ", "TICA-P vs ")]), "nbA_c7", "exec"), globals())
exec(compile(relabel(c10, [('"Pair"', '"TICA-P"'), ('"Triple"', '"TICA-H"')]), "nbA_c10", "exec"), globals())

tests = {}
fig_variants = ["log2_B_full_inverse"]  # A distorts per-RE PCC (fold offsets vs full-sample z); C == A (BIRD_true == atac_hv_log)
for var in fig_variants:
    tp = R[("TICA-P", "seen_RE_unseen_tissue", var)]
    th = R[("TICA-H", "seen_RE_unseen_tissue", var)]
    if not tp.index.equals(bird.index):
        # align by position (same 11,229 HV REs); recorded in the log
        tp = tp.set_axis(bird.index); th = th.set_axis(bird.index)
        note("index_note", "TICA and BIRD indices differ; aligned by row position (same HV RE order assumed)")
    COLORS = {"TICA-P": "#BAE1E8", "BIRD": "#FCE3BD", "Ropen": "#C2E1C4"}
    _, _, s, t, _ = plot_model_metric_distribution_w_p_val(  # noqa: F821
        dfs=[tp, bird, ropen], labels=["TICA-P", "BIRD", "Ropen"], metric="rmse", plot_type="violin",
        remove_outlier=True, iqr_mult=1.75, title="Per-RE RMSE (log2 scale)",
        out_pdf=str(FIG / f"L_Fig2b_TICAP_BIRD_Ropen_per_RE_rmse_{var}.pdf"), higher_is_better=False)
    tests[f"Fig2b_{var}"] = {"summary": s.to_dict("records"), "tests": None if t is None else t.to_dict("records")}
    plt.close("all")
    COLORS = {"TICA-P": "#BAE1E8", "TICA-H": "#DFC4DC"}
    _, _, s, t, _ = plot_pair_vs_triple_metric_distribution(  # noqa: F821
        dfs=[R[("TICA-P", "seen_RE_unseen_tissue", var)], R[("TICA-H", "seen_RE_unseen_tissue", var)]],
        labels=["TICA-P", "TICA-H"], metric="rmse", plot_type="violin", remove_outlier=True,
        higher_is_better=False, title="TICA-P vs TICA-H (log2 RMSE)",
        out_pdf=str(FIG / f"L_Supp5d_TICAP_vs_TICAH_per_RE_rmse_{var}.pdf"))
    tests[f"Supp5d_{var}"] = {"summary": s.to_dict("records"), "tests": None if t is None else t.to_dict("records")}
    plt.close("all")

# all-42-sample models: A == B (training set = all samples)
PRIMARY = {"unseen_RE_unseen_tissue": "log2_B_full_inverse", "unseen_RE_seen_tissue": "log2_A_fold_train"}
NICE = {"unseen_RE_unseen_tissue": "unseen REs, unseen tissues", "unseen_RE_seen_tissue": "unseen REs, seen tissues"}
COL = {"TICA-P": "#BAE1E8", "TICA-H": "#DFC4DC"}
for lab, cond in [("a", "unseen_RE_unseen_tissue"), ("c", "unseen_RE_seen_tissue")]:
    v = PRIMARY[cond]
    func.plot_metric_box_compare(R[("TICA-P", cond, v)], R[("TICA-H", cond, v)],
                                 metric="rmse", bin_size=100000, n_bins=5,
                                 out_pdf=str(FIG / f"L_Supp5{lab}_RMSE_{cond}_log2.pdf"))
    plt.close("all")
for lab, (model, cond) in zip("abcd", [("TICA-P", "unseen_RE_unseen_tissue"), ("TICA-H", "unseen_RE_unseen_tissue"),
                                        ("TICA-P", "unseen_RE_seen_tissue"), ("TICA-H", "unseen_RE_seen_tissue")]):
    func.plot_pcc_mse_distribution(R[(model, cond, PRIMARY[cond])].iloc[:100000],
                                   source_name=f"{model}: {NICE[cond]} (top 100k), log2 RMSE",
                                   out_pdf=str(FIG / f"L_Supp4{lab}_{model.replace('-', '')}_{cond}_100k_log2.pdf"),
                                   color=COL[model])
    plt.close("all")

LOG["tests"] = tests
(TAB / "L01_log.json").write_text(json.dumps(LOG, indent=1, default=str))
print(json.dumps(tests, indent=1, default=str)); print("done")
