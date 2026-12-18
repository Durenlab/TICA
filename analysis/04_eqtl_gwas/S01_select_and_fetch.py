"""S01 v2 (2026-12-09, gwas_newtraits_1209_v2): identical rules; only fix = candidate fine-mapping method/count from C01v4 (all credible sets, not
the first one), R0 also excludes grandparent phenotypes (as in the PICS tier), files reused from the 1209 / PICS folders, null-safe fetch.
S01 (2026-12-09): PRE-SPECIFIED selection of one GWAS study per disease trait (rule written before any 1209 result was seen), then
fetch its Open Targets credible sets with the unchanged Section 6 fetch script. Writes scripts/traits.tsv and results/S01_selection_all_candidates.tsv
(every candidate study with its pass/fail reason, for the report: shows the selection is not result-driven).

Trait level (fixed list, Hui 1209: disease, well known, clear tissue with both a TICA GTEx score and an ENCODE ChromBPNet model,
tissue not used by the current Fig 6 = skeletal muscle, whole blood, atrial appendage):
  T2D->Pancreas, IBD->Colon_Transverse, Alzheimer/schizophrenia/bipolar/MDD->Brain_Frontal_Cortex_BA9 (DLPFC model),
  breast carcinoma->Breast_Mammary_Tissue, prostate carcinoma->Prostate, asthma->Lung, atopic eczema/psoriasis->Skin_Sun_Exposed_Lower_leg.
  Excluded a priori: Parkinson disease (no substantia nigra ChromBPNet model), BMI and waist-hip ratio (not diseases; tissue unclear).
Study level (applied in this order, first study that passes is used):
  R0 (added after listing candidate studies, before any 1209 TICA result): the study phenotype is the disease itself; excluded if trait_from_source
     matches pleiotropy / MTAG / polygenic risk score / biological father|mother|sibling / takes medication.
  R1 GWAS with SuSiE-inf credible sets (same fine-mapping tier as Fig 6)
  R2 >= 50 credible sets
  R3 N >= 50,000 and, if case-control, >= 5,000 cases
  R4 rank: most credible sets, then largest N
  R5 after fetching: < 90% single-variant SuSiE-inf sets (not lead-only) and >= 60 variants with PIP >= 0.5 before mapping; else next study (max 3 tried)."""
import subprocess, sys
from pathlib import Path
import pandas as pd
N = Path('${TICA_WORK}/Section6_new_finemap_test_1105/gwas_newtraits_1209_v2'); S6 = N.parent
OUT = N / 'scripts/traits.tsv'
if OUT.exists(): sys.exit('traits.tsv exists')
PY = '${HOME}/.conda/envs/hui_openness_bigred/bin/python'
TRAITS = {  # trait_query in C01 v3 -> (label stem, GTEx tissue, group, ChromBPNet model folder)
    'type 2 diabetes': ('Type 2 diabetes', 'Pancreas', 'Pancreas', 'pancreas_ATAC'),
    'inflammatory bowel disease': ('Inflammatory bowel disease', 'Colon_Transverse', 'Colon', 'colon_transverse_ATAC'),
    'Alzheimer disease': ("Alzheimer's disease", 'Brain_Frontal_Cortex_BA9', 'Brain', 'dlpfc_DNase'),
    'schizophrenia': ('Schizophrenia', 'Brain_Frontal_Cortex_BA9', 'Brain', 'dlpfc_DNase'),
    'bipolar disorder': ('Bipolar disorder', 'Brain_Frontal_Cortex_BA9', 'Brain', 'dlpfc_DNase'),
    'major depressive disorder': ('Major depression', 'Brain_Frontal_Cortex_BA9', 'Brain', 'dlpfc_DNase'),
    'breast carcinoma': ('Breast cancer', 'Breast_Mammary_Tissue', 'Breast', 'breast_epithelium_ATAC'),
    'prostate carcinoma': ('Prostate cancer', 'Prostate', 'Prostate', 'prostate_gland_ATAC'),
    'asthma': ('Asthma', 'Lung', 'Lung', 'lung_ATAC'),
    'atopic eczema': ('Atopic eczema', 'Skin_Sun_Exposed_Lower_leg', 'Skin', 'skin_lower_leg_DNase'),
    'psoriasis': ('Psoriasis', 'Skin_Sun_Exposed_Lower_leg', 'Skin', 'skin_lower_leg_DNase'),
}
EXCLUDED = {'Parkinson disease': 'no substantia nigra ChromBPNet model', 'body mass index': 'not a disease; tissue unclear', 'waist-hip ratio': 'not a disease; tissue unclear'}
C = pd.read_csv(N / 'results/C01_ot_candidate_studies_v4.tsv', sep='\t')   # v2: method from counts over ALL credible sets (C01v4)
C = C[C.trait_query != 'CURRENT'].copy()
rows, chosen = [], []
for tq, g in C.groupby('trait_query', sort=False):
    if tq in EXCLUDED:
        for r in g.itertuples(): rows.append(dict(trait_query=tq, study=r.study, status='trait excluded a priori', reason=EXCLUDED[tq]))
        continue
    g = g.copy(); g['n_cases_f'] = pd.to_numeric(g.n_cases, errors='coerce').fillna(0); g['n_samples_f'] = pd.to_numeric(g.n_samples, errors='coerce').fillna(0)
    g['cc'] = g.n_cases_f > 0
    BAD = r'pleiotropy|MTAG|polygenic risk|Biological (Father|Mother|Sibling|Grandparent)|Takes medication'
    def why(r):
        if pd.Series([str(r.trait_from_source)]).str.contains(BAD, case=False, regex=True).iloc[0]: return f'R0 phenotype: {r.trait_from_source}'
        if r.finemapping != 'SuSiE-inf': return f'R1 fine-mapping = {r.finemapping}'
        if r.n_credible_sets < 50: return f'R2 only {r.n_credible_sets} credible sets'
        if r.n_samples_f < 50000: return f'R3 N = {int(r.n_samples_f):,}'
        if r.cc and r.n_cases_f < 5000: return f'R3 cases = {int(r.n_cases_f):,}'
        return ''
    g['fail'] = g.apply(why, axis=1)
    ok = g[g.fail == ''].sort_values(['n_credible_sets', 'n_samples_f'], ascending=False)
    for r in g[g.fail != ''].itertuples(): rows.append(dict(trait_query=tq, study=r.study, status='fails study rule', reason=r.fail))
    picked, tried = None, 0
    for r in ok.itertuples():
        if picked is not None: rows.append(dict(trait_query=tq, study=r.study, status='passes R1-R3, not needed (lower rank)', reason='')); continue
        if tried >= 3: rows.append(dict(trait_query=tq, study=r.study, status='passes R1-R3, not tried (3 tried)', reason='')); continue
        tried += 1; out = N / f'data/{r.study}_cs.tsv'
        if not out.exists():
            for src in (S6 / f'data/opentargets_api/{r.study}_cs.tsv', S6 / f'gwas_newtraits_1209/data/{r.study}_cs.tsv', S6 / f'gwas_newtraits_1209_pics/data/{r.study}_cs.tsv'):
                if src.exists(): out.write_bytes(src.read_bytes()); break
            else: subprocess.run([PY, '-I', str(S6 / 'gwas_newtraits_1209_pics/scripts/01p_fetch_ot_cs.py'), r.study, str(out)], check=True)   # null-safe fetch
        d = pd.read_csv(out, sep='\t', dtype=str); d['pip'] = d.pip.astype(float); d['locus_size'] = d.locus_size.astype(int)
        s = d[(d.finemapping_method == 'SuSiE-inf') & (d.locus_size <= 50)]
        single = (s.groupby('credible_set_id').size() == 1).mean() if len(s) else 1.0
        n05 = s[s.pip >= 0.5].variant_id_GRCh38.nunique()
        if single >= 0.9 or n05 < 60:
            rows.append(dict(trait_query=tq, study=r.study, status='fails R5 after fetch', reason=f'single-variant sets {single:.0%}, PIP>=0.5 variants {n05}')); continue
        picked = r.study
        rows.append(dict(trait_query=tq, study=r.study, status='SELECTED', reason=f'rank {tried}; single-variant sets {single:.0%}; PIP>=0.5 variants {n05}'))
        lab, tis, grp, mdl = TRAITS[tq]
        chosen.append(dict(study=r.study, label=f'{lab} ({r.author} {str(r.date)[:4]})', tissue=tis, group=grp, chrombpnet_model=mdl,
                           n_samples=int(r.n_samples_f), n_cases=int(r.n_cases_f) if r.cc else None, n_credible_sets=int(r.n_credible_sets)))
    if picked is None: rows.append(dict(trait_query=tq, study='', status='NO STUDY SELECTED', reason='no study passed R1-R5'))
for tq in TRAITS:
    if tq not in set(C.trait_query): rows.append(dict(trait_query=tq, study='', status='NO STUDY SELECTED', reason='no Open Targets GWAS with >= 20 credible sets'))
A = pd.DataFrame(rows).merge(C[['trait_query', 'study', 'trait_from_source', 'n_samples', 'n_cases', 'author', 'date', 'n_credible_sets', 'finemapping']], how='left', on=['trait_query', 'study'])
A.to_csv(N / 'results/S01_selection_all_candidates.tsv', sep='\t', index=False)
pd.DataFrame(chosen).to_csv(OUT, sep='\t', index=False)
print(pd.DataFrame(chosen).to_string()); print(A.status.value_counts().to_string())
