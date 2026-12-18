"""Download JASPAR 2024 CORE vertebrate matrix annotations (TFClass family/class).

Output: external_data/JASPAR2024_CORE_vertebrates_tfclass.tsv
One row per (matrix, TF name); heterodimer matrices (e.g. "FOS::JUN") are split.
"""
import json, sys, time, urllib.request
import pandas as pd

out = sys.argv[1]
url = "https://jaspar.elixir.no/api/v1/matrix/?collection=CORE&tax_group=vertebrates&version=latest&page_size=500&format=json"
rows = []
while url:
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.load(r)
    for m in d["results"]:
        with urllib.request.urlopen(m["url"] + "?format=json", timeout=60) as r2:
            det = json.load(r2)
        for name in det["name"].split("::"):
            rows.append({
                "matrix_id": det["matrix_id"],
                "jaspar_name": det["name"],
                "TF": name.upper(),
                "tf_family": ";".join(det.get("family", [])),
                "tf_class": ";".join(det.get("class", [])),
                "species": ";".join(s.get("name", "") for s in det.get("species", [])),
            })
        time.sleep(0.05)
    url = d.get("next")
pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
print(len(rows), "rows written")
