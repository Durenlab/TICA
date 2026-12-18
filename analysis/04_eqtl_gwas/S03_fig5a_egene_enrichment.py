#!/usr/bin/env python3
"""Fig 5a family (Section4_eQTL notebooks, logic unchanged) for one score folder.
  - eGene_enrichment_cutoff_sensitivity_FULL_relaxed.ipynb : cutoff sensitivity (top 1k..10k) + relaxed fractions (Fig 5a)
  - eQTL_enrichment_top0p1_clean.ipynb                        : eGene / eQTL enrichment in the top 0.1% (text numbers)
  - eGene_enrichment_violin_top1k_10k_100k.ipynb             : top 1k / 10k / 100k violin
Usage: python S03_fig5a_egene_enrichment.py SCORE_DIR OUT_DIR
SCORE_DIR = Palmetto_0824_backup/full_eQTL_w_score_n_beta (46 tissues, reproduction) or the 48-tissue folder."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

SCORE_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path('${TICA_PALMETTO}_0824_backup/eQTL_files')
EGENE_DIR, EQTL_DIR = ROOT / 'egene_processed_se', ROOT / 'eQTL_processed_se'
CUTOFFS = list(range(1_000, 10_001, 1_000)); DISPLAY_TOP_N = [1_000, 3_000, 10_000]
RELAXED = np.array([0.001, 0.003, 0.01, 0.03, 0.10, 0.30, 0.50, 1.00]); VIOLIN_N = [1_000, 10_000, 100_000]
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'xtick.labelsize': 9, 'ytick.labelsize': 10})


def flags(df, annotation_file):          # egene_flags() of the notebooks (eQTL flag in top0p1 uses the same 4-key match)
    keys = ['chr', 'end', 'ref', 'alt']
    ann = pd.read_csv(annotation_file, sep='\t', header=None, usecols=[0, 1, 2, 3]); ann.columns = keys
    left = df[keys].copy()
    for fr in (left, ann):
        fr['chr'] = fr['chr'].astype(str).str.replace(r'^chr', '', regex=True, case=False)
        fr['end'] = pd.to_numeric(fr['end'], errors='coerce'); fr['ref'] = fr['ref'].astype(str); fr['alt'] = fr['alt'].astype(str)
    hits = left.merge(ann.drop_duplicates(keys).assign(hit=True), on=keys, how='left')
    return hits['hit'].fillna(False).to_numpy(bool)


tissues = sorted({p.stem for p in SCORE_DIR.glob('*.bed')} & {p.stem for p in EGENE_DIR.glob('*.bed')})
eqtl_ok = {p.stem for p in EQTL_DIR.glob('*.bed')}
cut_rows, rel_rows, top_rows, vio_rows, tinfo = [], [], [], [], []
for t in tissues:
    df = pd.read_csv(SCORE_DIR / f'{t}.bed', sep='\t', usecols=['chr', 'end', 'ref', 'alt', 'modified_score'])
    df['is_egene'] = flags(df, EGENE_DIR / f'{t}.bed')
    if t in eqtl_ok: df['is_eqtl'] = flags(df, EQTL_DIR / f'{t}.bed')
    # top 0.1% (percentile threshold, NaN scores excluded from the threshold only — as in the notebook)
    thr = np.percentile(df['modified_score'].dropna(), 99.9); top = df[df['modified_score'] >= thr]
    for lab, col in (('eGene', 'is_egene'), ('eQTL', 'is_eqtl')):
        if col not in df: continue
        b = df[col].mean(); r = top[col].mean()
        top_rows.append({'Tissue': t, 'Type': lab, 'Total SNPs': len(df), 'Top 0.1% SNPs': len(top),
                         'Significant SNPs in top 0.1%': int(top[col].sum()), 'Baseline rate': b, 'Top 0.1% rate': r,
                         'Enrichment': r / b if b > 0 else np.nan})
    d = df.dropna(subset=['modified_score']).sort_values('modified_score', ascending=False)
    base = d['is_egene'].mean()
    tinfo.append({'Tissue': t, 'SNPs ranked': len(d), 'eGene lead variants among ranked SNPs': int(d.is_egene.sum()), 'Baseline rate': base})
    for n in CUTOFFS:
        tp = d.head(min(n, len(d))); cut_rows.append({'Tissue': t, 'Top N': n, 'Enrichment': tp.is_egene.mean() / base})
    for n in VIOLIN_N:
        tp = d.head(min(n, len(d)))
        vio_rows.append({'Tissue': t, 'Top N': n, 'SNPs used': len(tp), 'SNPs ranked': len(d), 'eGenes in top': int(tp.is_egene.sum()),
                         'Baseline rate': base, 'Top rate': tp.is_egene.mean(), 'Enrichment': tp.is_egene.mean() / base})
    for f in RELAXED:
        n = max(1, int(np.ceil(len(d) * f))); tp = d.head(n)
        rel_rows.append({'Tissue': t, 'Fraction': f, 'Percent selected': 100 * f, 'SNPs used': n,
                         'Enrichment': tp.is_egene.mean() / base if base > 0 else np.nan})
    print(t, len(d), flush=True)

cut, rel, top, vio, tinfo = map(pd.DataFrame, (cut_rows, rel_rows, top_rows, vio_rows, tinfo))
for name, x in (('cutoff_sensitivity', cut), ('relaxed_fractions', rel), ('top0p1_enrichment_by_tissue', top),
                ('top1k_10k_100k_by_tissue', vio), ('tissue_info', tinfo)):
    x.to_csv(OUT / f'{name}.tsv', sep='\t', index=False)

# ---- cutoff-sensitivity diagnostics (notebook cell 4) ----
pivot = cut.pivot(index='Tissue', columns='Top N', values='Enrichment').dropna()
first, last = pivot[CUTOFFS[0]], pivot[CUTOFFS[-1]]
ep = wilcoxon(first - last, alternative='greater').pvalue
rho = pivot.apply(lambda r: spearmanr(np.log10(CUTOFFS), r[CUTOFFS]).statistic, axis=1)
tp_ = wilcoxon(rho, alternative='less').pvalue
lr = np.log(last / first).replace([np.inf, -np.inf], np.nan).dropna(); dl = np.log1p(0.10)
pl, pu = ttest_1samp(lr, -dl, alternative='greater').pvalue, ttest_1samp(lr, dl, alternative='less').pvalue
rs = rel.groupby('Percent selected').Enrichment.agg(mean='mean', sem='sem', median='median').reset_index()
tp01 = top[top.Type == 'eGene'].Enrichment; tq01 = top[top.Type == 'eQTL'].Enrichment
vp = vio.pivot(index='Tissue', columns='Top N', values='Enrichment')
K = dict(n_tissues=len(tissues), tissues=tissues, mean_enrich_top1k=float(first.mean()), mean_enrich_top10k=float(last.mean()),
         endpoint_wilcoxon_p=ep, median_tissue_rho=float(rho.median()), trend_wilcoxon_p=tp_, equiv_p_lower=pl, equiv_p_upper=pu,
         relaxed_mean={f'{r["Percent selected"]:g}%': r['mean'] for _, r in rs.iterrows()},
         top0p1_egene_mean=float(tp01.mean()), top0p1_egene_median=float(tp01.median()), top0p1_egene_min=float(tp01.min()), top0p1_egene_max=float(tp01.max()),
         top0p1_eqtl_mean=float(tq01.mean()), top0p1_eqtl_median=float(tq01.median()), top0p1_eqtl_min=float(tq01.min()), top0p1_eqtl_max=float(tq01.max()),
         violin_mean={int(c): float(vp[c].mean()) for c in vp}, violin_median={int(c): float(vp[c].median()) for c in vp},
         violin_wilcoxon={f'{a}vs{b}': float(wilcoxon(vp[a], vp[b]).pvalue) for a, b in ((1000, 10000), (10000, 100000), (1000, 100000))})
(OUT / 'numbers.json').write_text(json.dumps(K, indent=1, default=float))


def mark(ax, t_hi):
    for t, c in t_hi.items(): pass


HI = {'Brain_Cortex': '#C0392B', 'Adrenal_Gland': '#D68910'}
# ---- Fig 5a: relaxed fractions ----
rp = rel.pivot(index='Tissue', columns='Percent selected', values='Enrichment')
fig, ax = plt.subplots(figsize=(5.6, 4.3)); x = rs['Percent selected'].to_numpy()
for t, row in rp.iterrows():
    ax.plot(x, row[x], color=HI.get(t, '0.75'), alpha=0.9 if t in HI else 0.22, lw=1.2 if t in HI else 0.7, zorder=3 if t in HI else 1,
            label=t.replace('_', ' ') if t in HI else None)
m, ci = rs['mean'].to_numpy(), 1.96 * rs['sem'].to_numpy()
ax.fill_between(x, m - ci, m + ci, color='#DFC4DC', alpha=0.45); ax.plot(x, m, color='#8E5C89', marker='o', lw=2, label='Mean ± 95% CI')
ax.axhline(1, color='0.35', ls='--', lw=1, label='Baseline'); ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels([f'{v:g}' for v in x])
ax.set_xlabel('Ranked SNPs selected (%)'); ax.set_ylabel('eGene enrichment')
ax.set_title(f'Enrichment under progressively relaxed selection ({len(tissues)} tissues)', fontsize=11)
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', ls=':', color='0.85'); ax.legend(frameon=False, fontsize=8)
ax.text(1, -0.20, 'At 100%, enrichment equals 1 by definition.', transform=ax.transAxes, ha='right', fontsize=9)
fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(OUT / f'Fig5a_eGene_enrichment_relaxed_cutoffs.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- cutoff sensitivity (notebook cell 5) ----
summ = cut.groupby('Top N').Enrichment.agg(mean='mean', sem='sem').reindex(CUTOFFS).reset_index()
sel = cut[cut['Top N'].isin(DISPLAY_TOP_N)].copy(); sel['Cutoff'] = sel['Top N'].map(lambda n: f'Top {n // 1000}k')
order = [f'Top {n // 1000}k' for n in DISPLAY_TOP_N]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={'width_ratios': [1.35, 1]})
for t, row in pivot.iterrows():
    axes[0].plot(CUTOFFS, row[CUTOFFS], color=HI.get(t, '0.75'), alpha=0.9 if t in HI else 0.25, lw=1.2 if t in HI else 0.7)
axes[0].fill_between(summ['Top N'], summ['mean'] - 1.96 * summ['sem'], summ['mean'] + 1.96 * summ['sem'], color='#DFC4DC', alpha=0.45)
axes[0].plot(summ['Top N'], summ['mean'], color='#8E5C89', marker='o', lw=2)
axes[0].set_title('Cutoff sensitivity'); axes[0].set_xlabel('Number of top-ranked SNPs'); axes[0].set_ylabel('eGene enrichment')
axes[0].ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
sns.violinplot(data=sel, x='Cutoff', y='Enrichment', order=order, hue='Cutoff', palette=['#E3D2E2', '#CDAECC', '#B789B4'], legend=False,
               inner=None, cut=0, linewidth=0.9, width=0.75, ax=axes[1])
sns.stripplot(data=sel[~sel.Tissue.isin(HI)], x='Cutoff', y='Enrichment', order=order, color='black', alpha=0.35, size=3.3, jitter=0.12, ax=axes[1])
for t, c in HI.items():
    s_ = sel[sel.Tissue == t]
    if len(s_): axes[1].scatter([order.index(v) for v in s_.Cutoff], s_.Enrichment, color=c, s=26, zorder=7, label=t.replace('_', ' '))
st = sel.groupby('Cutoff').Enrichment.agg(mean='mean', median='median').reindex(order); xx = np.arange(len(order))
axes[1].vlines(xx, st['median'], st['mean'], color='black', lw=2, zorder=5)
axes[1].scatter(xx, st['mean'], s=38, facecolor='white', edgecolor='black', linewidth=1.2, zorder=6, label='Mean')
axes[1].scatter(xx, st['median'], s=90, marker='_', color='black', linewidth=2.2, zorder=6, label='Median')
axes[1].legend(frameon=False, fontsize=8); axes[1].set_title('Pre-specified display cutoffs'); axes[1].set_xlabel('Ranked SNP cutoff'); axes[1].set_ylabel('eGene enrichment')
for a in axes: a.axhline(1, color='0.45', ls='--', lw=0.9); a.spines[['top', 'right']].set_visible(False); a.grid(axis='y', ls=':', color='0.85'); a.set_axisbelow(True)
fig.suptitle(f'eGene enrichment across SNP-selection cutoffs ({len(tissues)} tissues)', fontsize=14, y=1.02); fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(OUT / f'Supp_eGene_cutoff_sensitivity.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- top 0.1% eGene / eQTL violins (top0p1 notebook, plot_enrichment) ----
fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.8))
for ax, kind in zip(axs, ('eGene', 'eQTL')):
    dp = top[top.Type == kind]
    sns.violinplot(data=dp, y='Enrichment', color='#B0B0B0', inner=None, linewidth=1.2, cut=0, width=0.55, ax=ax)
    sns.stripplot(data=dp[~dp.Tissue.isin(HI)], y='Enrichment', color='black', alpha=0.35, size=4, jitter=0.08, ax=ax)
    for t, c in HI.items():
        v = dp[dp.Tissue == t].Enrichment
        if len(v): ax.scatter([0], v, color=c, s=30, zorder=5)
    ax.text(0.97, 0.97, f'Mean = {dp.Enrichment.mean():.2f}\nMedian = {dp.Enrichment.median():.2f}\nn = {len(dp)} tissues',
            transform=ax.transAxes, ha='right', va='top', fontsize=10)
    ax.set_title(f'{kind} enrichment, top 0.1%', fontsize=11); ax.set_xticks([0]); ax.set_xticklabels(['Top 0.1%']); ax.set_ylabel('Enrichment')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', ls='--', alpha=0.3)
fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(OUT / f'Supp_top0p1_eGene_eQTL_enrichment.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- top 1k / 10k / 100k violin ----
vs = vio.copy(); vs['Cutoff'] = vs['Top N'].map(lambda n: f'Top {n // 1000}k'); ov = [f'Top {n // 1000}k' for n in VIOLIN_N]
fig, ax = plt.subplots(figsize=(3.6, 3.2))
sns.violinplot(data=vs, x='Cutoff', y='Enrichment', order=ov, hue='Cutoff', palette=['#E3D2E2', '#CDAECC', '#B789B4'], legend=False,
               inner=None, cut=0, linewidth=0.8, width=0.75, ax=ax)
sns.stripplot(data=vs[~vs.Tissue.isin(HI)], x='Cutoff', y='Enrichment', order=ov, color='black', alpha=0.35, size=2.6, jitter=0.12, ax=ax)
for t, c in HI.items():
    s_ = vs[vs.Tissue == t]
    if len(s_): ax.scatter([ov.index(v) for v in s_.Cutoff], s_.Enrichment, color=c, s=18, zorder=7)
ax.axhline(1, color='0.45', ls='--', lw=0.8); ax.set_xlabel(''); ax.set_ylabel('eGene enrichment'); ax.spines[['top', 'right']].set_visible(False)
ax.set_title(f'Top-N eGene enrichment ({len(tissues)} tissues)', fontsize=9); fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(OUT / f'Supp_eGene_violin_top1k_10k_100k.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)
print(json.dumps({k: v for k, v in K.items() if k != 'tissues'}, indent=0, default=float)); print('DONE')
