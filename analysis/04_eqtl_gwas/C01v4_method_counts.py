"""C01 v4 (2026-12-09, gwas_newtraits_1209_v2): fix of the v3 candidate table. v3 recorded each study's fine-mapping method from its FIRST
credible set only, so studies with mixed methods were mislabelled (e.g. IBD Liu 2023 GCST90292538 listed as PICS but has 285 SuSiE-inf sets).
Here every candidate study of the 11 disease queries is re-queried and its credible sets are counted by finemappingMethod.
Output results/C01_ot_candidate_studies_v4.tsv = v3 columns + n_cs_all, n_susie_inf, n_pics, n_other; and for the unchanged S01 rules:
finemapping = 'SuSiE-inf' if n_susie_inf > 0 else the majority method; n_credible_sets = n_susie_inf if SuSiE-inf else n_cs_all
(so R2 and the ranking count SuSiE-inf sets only)."""
import json, time, urllib.request
from pathlib import Path
import pandas as pd
N = Path('${TICA_WORK}/Section6_new_finemap_test_1105/gwas_newtraits_1209_v2'); N9 = N.parent / 'gwas_newtraits_1209'
API = "https://api.platform.opentargets.org/api/v4/graphql"; UA = {"User-Agent": "TICA-analysis/1.0", "Content-Type": "application/json"}
def q(query, var):
    for k in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(API, data=json.dumps({"query": query, "variables": var}).encode(), headers=UA), timeout=180)
            d = json.loads(r.read())
            if 'errors' in d: raise RuntimeError(d['errors'])
            return d['data']
        except Exception as e: err = e; time.sleep(5 * (k + 1))
    raise err
Q = "query($id:String!,$i:Int!){ study(studyId:$id){ credibleSets(page:{index:$i,size:500}){ count rows { finemappingMethod } } } }"
DIS = ['type 2 diabetes', 'inflammatory bowel disease', 'Alzheimer disease', 'schizophrenia', 'bipolar disorder', 'major depressive disorder',
       'breast carcinoma', 'prostate carcinoma', 'asthma', 'atopic eczema', 'psoriasis']
C = pd.read_csv(N9 / 'results/C01_ot_candidate_studies_v3.tsv', sep='\t')
cache = {}
for sid in C[C.trait_query.isin(DIS)].study.unique():
    i, cnt = 0, {}
    while True:
        d = q(Q, {"id": sid, "i": i})['study']['credibleSets']
        for r in d['rows']: cnt[r['finemappingMethod']] = cnt.get(r['finemappingMethod'], 0) + 1
        i += 1
        if i * 500 >= d['count'] or not d['rows']: break
    cache[sid] = cnt; print(sid, cnt, flush=True)
def fix(r):
    if r.trait_query not in DIS: return r
    c = cache[r.study]; ns, npi = c.get('SuSiE-inf', 0), c.get('PICS', 0); na = sum(c.values())
    r['n_cs_all'], r['n_susie_inf'], r['n_pics'], r['n_other'] = na, ns, npi, na - ns - npi
    r['finemapping_v3'] = r.finemapping
    r['finemapping'] = 'SuSiE-inf' if ns > 0 else max(c, key=c.get) if c else r.finemapping
    r['n_credible_sets'] = ns if ns > 0 else na
    return r
V4 = C.apply(fix, axis=1)
V4.to_csv(N / 'results/C01_ot_candidate_studies_v4.tsv', sep='\t', index=False)
ch = V4[V4.trait_query.isin(DIS) & (V4.finemapping != V4.finemapping_v3)]
print('studies whose method label changed:', len(ch)); print(ch[['trait_query', 'study', 'trait_from_source', 'finemapping_v3', 'finemapping', 'n_susie_inf', 'n_pics', 'n_cs_all']].to_string())
