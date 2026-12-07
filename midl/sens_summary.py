"""RULES_extras X1/X2 summary (validation only): Steer-5 macro-F1 of raw steered reports at λ ∈ {0.1,0.3,0.75,1.5} for
the main setting (layer 3, PCA 128; from the λ-selection runs) and every variant that finished. Aggregates only ->
results_midl/sensitivity.md"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, STEER_5, IDX, load_manifest, val_subset, ref_labels, Labeler

LAMS = [0.1, 0.3, 0.75, 1.5]
va = load_manifest("val"); sub = val_subset(va); Y = ref_labels("val", va)[sub]; L = Labeler()
def macro5(texts):
    P = L.many(texts); f = []
    for p in STEER_5:
        j = IDX[p]; tp = int(((Y[:, j] == 1) & (P[:, j] == 1)).sum())
        fp = int(((Y[:, j] == 0) & (P[:, j] == 1)).sum()); fn = int(((Y[:, j] == 1) & (P[:, j] == 0)).sum())
        f.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(f))
md = ["# Sensitivity (validation only, 400 studies; RULES_extras.md). Steer-5 macro-F1 of raw steered reports", "",
      "Descriptive only: nothing here changes the method, λ, or any test number.", ""]
for m in ("8b", "3b"):
    md += [f"## {m.upper()}", "", "| setting | baseline | " + " | ".join(f"λ={l}" for l in LAMS) + " | best of 4 |", "|---" * (len(LAMS) + 3) + "|"]
    for tag, label, pat in [("", "layer 3, PCA 128 (main)", "shard*of03"), ("_L1", "layer 1", "shard*"), ("_L8", "layer 8", "shard*"),
                            ("_L16", "layer 16", "shard*"), ("_pca32", "PCA 32", "shard*"), ("_pca64", "PCA 64", "shard*"),
                            ("_pca256", "PCA 256", "shard*")]:
        rows = {}
        for f in glob.glob(f"{W}/runs/{m}_val_pare{tag}/{pat}/records.jsonl"):
            for l in open(f):
                r = json.loads(l); rows[r["i"]] = r
        if sorted(rows) != sorted(sub):
            md.append(f"| {label} | not complete ({len(rows)}/{len(sub)}) |" + " |" * (len(LAMS) + 1)); continue
        base = macro5([rows[i]["baseline"] for i in sub])
        vals = [macro5([rows[i]["texts"].get(str(float(l)), rows[i]["baseline"]) for i in sub]) for l in LAMS]
        md.append(f"| {label} | {base:.4f} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {max(vals):.4f} (λ={LAMS[int(np.argmax(vals))]}) |")
    md.append("")
open(f"{PROJ}/results_midl/sensitivity.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
