"""Audit (reviewer blocker 3 + minor 19): the unsteered generation and features from steer.py must equal the baseline
path used for training/test (8B: Stage A pass via generate(); 3B: saved original baseline + features), on 20 training
studies. Prints counts and max differences only. usage: check_train_baseline.py --model {8b,3b}; exit 1 on failure."""
import os, sys, json, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, E, load_manifest

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="_base20"); a = ap.parse_args()
tr = load_manifest("train")
rows = {}
for f in glob.glob(f"{W}/runs/{a.model}_train_pare{a.tag}/shard*/records.jsonl"):
    for l in open(f):
        r = json.loads(l); rows[r["i"]] = r
F = {}
for f in glob.glob(f"{W}/runs/{a.model}_train_pare{a.tag}/shard*/feats_*.npz"):
    z = np.load(f)
    for j, i in enumerate(z["i"]): F[int(i)] = (z["l3"][j], z["l31"][j])
res = {"n_records": len(rows), "n_feats": len(F)}
same_text = 0; d3 = d31 = 0.0
if a.model == "8b":
    ref, refF = {}, {}
    for f in glob.glob(f"{W}/refit/8b/train/shard*/records.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["i"] in rows: ref[r["i"]] = r["candidate_findings"]
    for f in glob.glob(f"{W}/refit/8b/train/shard*/chunk_*.npz"):
        z = np.load(f)
        for j, i in enumerate(z["i"]):
            if int(i) in rows: refF[int(i)] = (z["l3"][j], z["l31v"][j])
    for i, r in rows.items():
        assert r["study_id"] == tr[i]["study_id"]
        same_text += r["baseline"] == ref.get(i)
        if i in refF and i in F:
            d3 = max(d3, float(np.abs(F[i][0].astype(np.float16).astype(np.float32) - refF[i][0].astype(np.float32)).max()))
            d31 = max(d31, float(np.abs(F[i][1] - refF[i][1]).max()))
    res["n_reference_found"] = len(ref); res["n_reference_feats"] = len(refF)
else:
    saved = json.load(open(f"{E}/pare_13_3b/train_baseline_reports.json"))["results"]
    st = np.load(f"{E}/pare_13_3b/train_steer.npy", mmap_mode="r"); pr = np.load(f"{E}/pare_13_3b/train_probe.npy", mmap_mode="r")
    for i, r in rows.items():
        assert saved[i]["study_id"] == r["study_id"] == tr[i]["study_id"]          # matched by study id
        same_text += r["baseline"] == saved[i]["candidate_findings"]
        if i in F:
            d3 = max(d3, float(np.abs(F[i][0] - np.asarray(st[i], np.float32)).max()))
            d31 = max(d31, float(np.abs(F[i][1] - np.asarray(pr[i], np.float32)).max()))
    res["n_reference_found"] = len(rows)
res.update(same_text=same_text, l3_max_abs_diff=d3, l31_max_abs_diff=d31)
# reports must be identical; features: 3B bit-identical expected (0d); 8B: generate() first call vs plain forward, report
ok = res["n_records"] == 20 and res["n_feats"] == 20 and res["n_reference_found"] == 20 and same_text == 20
if a.model == "3b": ok &= d3 == 0.0 and d31 == 0.0
else: ok &= res["n_reference_feats"] == 20 and d3 <= 1e-2 and d31 <= 1e-2
print(json.dumps(res)); print("CHECK_TRAIN_BASELINE", a.model, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
