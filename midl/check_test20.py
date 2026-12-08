"""Checkpoint/resume and determinism test on 20 validation studies. Prints counts and PASS/FAIL only.
Run A: first process is killed in the middle of writing record 8 (--crash_after 7), then resumed to 20.
Run B: fresh 20. Both with lambdas 0 + grid. Usage: check_test20.py --model {8b,3b}; exit code 1 on failure."""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, LAMBDA_GRID, load_manifest, val_subset

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
def load(tag):
    rows, cfg = [], []
    for d in sorted(glob.glob(f"{W}/runs/{a.model}_val_pare{tag}/shard*")):
        raw = open(f"{d}/records.jsonl", "rb").read()
        assert raw.endswith(b"\n"), "records file does not end with a complete line"
        rows += [json.loads(l) for l in raw.decode().splitlines()]
        cfg.append(json.load(open(f"{d}/config.json")))
    return rows, cfg
(A, cA), (B, cB) = load("_x20a"), load("_x20b")
expected = val_subset(load_manifest("val"))[:20]
res = {}
ia, ib = [r["i"] for r in A], [r["i"] for r in B]
res["n_A"], res["n_B"] = len(A), len(B)
res["dup_A"], res["dup_B"] = len(ia) - len(set(ia)), len(ib) - len(set(ib))
res["A_covers_expected"] = sorted(ia) == sorted(expected); res["B_covers_expected"] = sorted(ib) == sorted(expected)
res["A_was_resumed"] = len(cA) == 1 and len(cA[0]["starts"]) == 2 and cA[0]["starts"][1]["done_before"] == 7
bA = {r["i"]: r for r in A}; bB = {r["i"]: r for r in B}
keys = sorted(set(ia) & set(ib))
res["identical_A_vs_B"] = sum(bA[i]["baseline"] == bB[i]["baseline"] and bA[i]["texts"] == bB[i]["texts"]
                              and bA[i]["fired"] == bB[i]["fired"] for i in keys)
fired = [r for r in A if r["fired"]]
res["n_fired"] = len(fired)
res["lambda0_equals_baseline"] = sum(r["texts"].get("0.0") == r["baseline"] for r in fired)
res["all_lams_present"] = sum(all(str(float(l)) in r["texts"] for l in [0.0] + LAMBDA_GRID) for r in fired)
res["unfired_have_no_texts"] = sum(not r["texts"] for r in A if not r["fired"]) == sum(not r["fired"] for r in A)
res["empty_texts (reported, not a failure)"] = sum(1 for r in A for t in list(r["texts"].values()) + [r["baseline"]] if not t.strip())
res["steered_differs_from_baseline_any"] = sum(any(t != r["baseline"] for k, t in r["texts"].items() if k != "0.0") for r in fired)
ok = (res["n_A"] == res["n_B"] == 20 and res["dup_A"] == res["dup_B"] == 0 and res["A_covers_expected"]
      and res["B_covers_expected"] and res["A_was_resumed"] and res["identical_A_vs_B"] == 20 and res["n_fired"] > 0
      and res["lambda0_equals_baseline"] == res["n_fired"] and res["all_lams_present"] == res["n_fired"]
      and res["unfired_have_no_texts"] and res["steered_differs_from_baseline_any"] > 0)
print(json.dumps(res))
print("CHECK_TEST20", a.model, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
