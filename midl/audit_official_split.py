"""Audit (review minor 25): do the train / val / test manifests belong to the official MIMIC-CXR-JPG split
(train / validate / test)? Reads the official split csv inside the data folder; prints counts only."""
import os, sys, glob, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_manifest, PROJ
cands = glob.glob("/DATA1/obed/jamir/data/MIMIC-CXR/*split*.csv*")
assert len(cands) == 1, f"expected one split csv, found {len(cands)}"
sp = pd.read_csv(cands[0]).drop_duplicates("study_id").set_index("study_id")["split"]
res = {}
for k in ("train", "val", "test"):
    c = pd.Series([sp.get(int(s["study_id"]), "missing") for s in load_manifest(k)]).value_counts().to_dict()
    res[k] = {str(a): int(b) for a, b in c.items()}
want = {"train": "train", "val": "validate", "test": "test"}
ok = all(set(res[k]) == {want[k]} for k in res)
res["PASS"] = ok
json.dump(res, open(f"{PROJ}/results_midl/audit_official_split.json", "w"), indent=1)
print(json.dumps(res)); print("AUDIT_OFFICIAL_SPLIT", "PASS" if ok else "FAIL")
