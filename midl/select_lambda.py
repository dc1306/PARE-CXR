"""R5: select lambda on the 400 validation studies (raw steered reports, macro-F1 over the 5 steered labels).
Prints the curve (aggregates) and the selected value; writes selection/selected_lambda.json and results_midl/lambda_selection_<model>.md.
Usage: select_lambda.py --model {8b,3b}"""
import os, sys, json, glob, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, STEER_5, IDX, LAMBDA_GRID, load_manifest, val_subset, ref_labels, Labeler

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
va = load_manifest("val"); sub = val_subset(va)
rows, cfgs = {}, []
dirs = sorted(glob.glob(f"{W}/runs/{a.model}_val_pare/shard*of03"))
assert len(dirs) == 3 and not set(glob.glob(f"{W}/runs/{a.model}_val_pare/shard*")) - set(dirs), "unexpected shard folders"
for d in dirs:
    cfgs.append(json.load(open(f"{d}/config.json"))["fixed"])
    for l in open(f"{d}/records.jsonl"):
        r = json.loads(l); assert r["i"] not in rows, "duplicate study across shards"; rows[r["i"]] = r
assert sorted(rows) == sorted(sub), f"selection runs incomplete: {len(rows)}/{len(sub)}"
assert all(c["lams"] == LAMBDA_GRID and c["comp_sha256"] == cfgs[0]["comp_sha256"] for c in cfgs), "mixed settings"
for i in sub:
    if rows[i]["fired"]:
        assert all(str(float(l)) in rows[i]["texts"] for l in LAMBDA_GRID), "a fired study is missing a lambda"
    else:
        assert not rows[i]["texts"], "an unfired study has steered text"
Y = ref_labels("val", va)[sub]
L = Labeler()
def macro5(texts):
    P = L.many(texts); f = []
    for p in STEER_5:
        j = IDX[p]; tp = int(((Y[:, j] == 1) & (P[:, j] == 1)).sum())
        fp = int(((Y[:, j] == 0) & (P[:, j] == 1)).sum()); fn = int(((Y[:, j] == 1) & (P[:, j] == 0)).sum())
        f.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(f)), f
base, _ = macro5([rows[i]["baseline"] for i in sub])
curve = {}
for lam in LAMBDA_GRID:
    curve[lam] = macro5([rows[i]["texts"].get(str(float(lam)), rows[i]["baseline"]) for i in sub])
best = max(round(curve[l][0], 4) for l in LAMBDA_GRID)
sel = min(l for l in LAMBDA_GRID if round(curve[l][0], 4) == best)        # ties -> smaller lambda
gate = float(np.mean([bool(rows[i]["fired"]) for i in sub]))
path = f"{W}/selection/selected_lambda.json"
d = json.load(open(path)) if os.path.exists(path) else {}
assert a.model not in d, "lambda already selected for this model; selection is done once"
d[a.model] = sel; d[f"{a.model}_created"] = time.strftime("%Y-%m-%d %H:%M:%S")
d[f"{a.model}_comp_sha256"] = cfgs[0]["comp_sha256"]; d[f"{a.model}_curve"] = {str(l): curve[l][0] for l in LAMBDA_GRID}
json.dump(d, open(path, "w"), indent=1)
md = [f"# λ selection, {a.model} (RULES.md R5), {len(sub)} validation studies with findings (seed 42)", "",
      f"Gate fired for {gate:.3f} of studies. Baseline Steer-5 macro-F1 = {base:.4f}.", "",
      "| λ | Steer-5 macro-F1 (raw steered) | Δ vs baseline | " + " | ".join(STEER_5) + " |",
      "|---|---|---|" + "---|" * 5]
for l in LAMBDA_GRID:
    m, f = curve[l]
    md.append(f"| {l} | {m:.4f}{' **(selected)**' if l == sel else ''} | {m - base:+.4f} | " + " | ".join(f"{x:.3f}" for x in f) + " |")
md += ["", f"Selected λ = {sel} (highest, ties to the smaller λ)."]
open(f"{PROJ}/results_midl/lambda_selection_{a.model}.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
