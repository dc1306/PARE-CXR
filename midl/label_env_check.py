"""Checks that the two conda environments give identical CheXbert labels.
Labels, in the current environment, (a) the reference findings of all validation studies and (b) the 3B and 8B
validation baseline + steered reports at the selected λ; saves midl_work/labelcheck/<env>.npy.
With --compare, compares the two saved arrays and the cached validation reference labels. Prints counts only. Usage: label_env_check.py [--compare 1]"""
import os, sys, json, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, load_manifest, val_subset, Labeler

ap = argparse.ArgumentParser(); ap.add_argument("--compare", type=int, default=0); a = ap.parse_args()
D = f"{W}/labelcheck"; os.makedirs(D, exist_ok=True)
if a.compare:
    x, y = np.load(f"{D}/chexagent_env.npy"), np.load(f"{D}/chexagent3b.npy")
    va = load_manifest("val"); ref = np.load(f"{W}/refit/ref_labels_val.npy")
    res = dict(n_texts=int(len(x)), rows_differ=int((x != y).any(1).sum()), cells_differ=int((x != y).sum()),
               cached_val_ref_vs_8b_env_rows_differ=int((ref != x[:len(va)]).any(1).sum()),
               cached_val_ref_vs_3b_env_rows_differ=int((ref != y[:len(va)]).any(1).sum()))
    res["PASS"] = res["rows_differ"] == 0 and res["cached_val_ref_vs_8b_env_rows_differ"] == 0
    json.dump(res, open(f"{PROJ}/results_midl/audit_label_envs.json", "w"), indent=1)
    print(json.dumps(res)); print("LABEL_ENV_CHECK", "PASS" if res["PASS"] else "FAIL"); sys.exit(0 if res["PASS"] else 1)
va = load_manifest("val"); sub = val_subset(va); sel = json.load(open(f"{W}/selection/selected_lambda.json"))
texts = [s.get("section_findings") or "" for s in va]
for m in ("3b", "8b"):
    rows = {}
    for f in glob.glob(f"{W}/runs/{m}_val_pare/shard*of03/records.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[r["i"]] = r
    LK = str(float(sel[m]))
    texts += [rows[i]["baseline"] for i in sub] + [rows[i]["texts"].get(LK, rows[i]["baseline"]) for i in sub]
env = "chexagent_env" if sys.version_info[:2] == (3, 10) else "chexagent3b"
y = Labeler().many(texts); np.save(f"{D}/{env}.npy", y)
print(f"{env}: labelled {len(texts)} texts")
