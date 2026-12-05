"""Audit items 7 and 9 on the 20-study validation tests. Prints counts + PASS/FAIL only (no text).
Run A = two parts (10 then 20, resumed); run B = fresh 20. Both with lams 0 + grid.
usage: check_test20.py --model {8b,3b}; exit code 1 on failure."""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, LAMBDA_GRID

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
def load(tag):
    rows = []
    for f in sorted(glob.glob(f"{W}/runs/{a.model}_val_pare{tag}/shard*/records.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return rows
A, B = load("_t20a"), load("_t20b")
res = {}
ia, ib = [r["i"] for r in A], [r["i"] for r in B]
res["n_A"], res["n_B"] = len(A), len(B)
res["dup_A"], res["dup_B"] = len(ia) - len(set(ia)), len(ib) - len(set(ib))
res["same_set"] = sorted(ia) == sorted(ib)
bA = {r["i"]: r for r in A}; bB = {r["i"]: r for r in B}
keys = sorted(set(ia) & set(ib))
res["identical_A_vs_B"] = sum(bA[i]["baseline"] == bB[i]["baseline"] and bA[i]["texts"] == bB[i]["texts"]
                              and bA[i]["fired"] == bB[i]["fired"] for i in keys)
fired = [r for r in A if r["fired"]]
res["n_fired"] = len(fired)
res["lambda0_equals_baseline"] = sum(r["texts"].get("0.0") == r["baseline"] for r in fired)
res["all_lams_present"] = sum(all(str(float(l)) in r["texts"] for l in [0.0] + LAMBDA_GRID) for r in fired)
res["empty_texts"] = sum(1 for r in A for t in list(r["texts"].values()) + [r["baseline"]] if not t.strip())
res["steered_differs_from_baseline_any"] = sum(any(t != r["baseline"] for k, t in r["texts"].items() if k != "0.0") for r in fired)
ok = (res["n_A"] == res["n_B"] == 20 and res["dup_A"] == res["dup_B"] == 0 and res["same_set"]
      and res["identical_A_vs_B"] == 20 and res["n_fired"] > 0 and res["lambda0_equals_baseline"] == res["n_fired"]
      and res["all_lams_present"] == res["n_fired"] and res["steered_differs_from_baseline_any"] > 0)
print(json.dumps(res))
print("CHECK_TEST20", a.model, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
