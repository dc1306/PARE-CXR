"""Audit item 2: subject (patient) and study overlap across train / val / test. Counts only."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_manifest, findings_idx, PROJ
res = {}
S = {k: load_manifest(k) for k in ("train", "val", "test")}
subj = {k: {int(s["subject_id"]) for s in m} for k, m in S.items()}
stud = {k: {int(s["study_id"]) for s in m} for k, m in S.items()}
for k in S:
    res[f"{k}_studies"], res[f"{k}_patients"], res[f"{k}_with_findings"] = len(S[k]), len(subj[k]), len(findings_idx(S[k]))
for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
    res[f"patients_{x}&{y}"] = len(subj[x] & subj[y]); res[f"studies_{x}&{y}"] = len(stud[x] & stud[y])
ok = all(v == 0 for k, v in res.items() if "&" in k)
res["PASS"] = ok
json.dump(res, open(f"{PROJ}/results_midl/audit_splits.json", "w"), indent=1)
print(json.dumps(res)); print("AUDIT_SPLITS", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
