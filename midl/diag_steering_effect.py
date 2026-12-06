"""Diagnostic requested by Darsh (2026-12-06): from the EXISTING validation λ-selection runs only (no tuning, no rule
change), at the selected λ per model: (1) share of gated studies whose steered report differs from the baseline;
(2) per steered pathology (studies where it was a steering target): how often raw steering adds a finding the reference
has (correct add), adds one it does not have (wrong add), removes one the baseline had correctly (harmful removal),
and removes one the baseline had wrongly (helpful removal). Aggregates only -> results_midl/diag_steering_effect.md"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, STEER_5, IDX, load_manifest, val_subset, ref_labels, Labeler

va = load_manifest("val"); sub = val_subset(va); Y = ref_labels("val", va)
sel = json.load(open(f"{W}/selection/selected_lambda.json"))
L = Labeler()
md = ["# Diagnostic: what raw steering changes (validation, 400 studies, selected λ; no tuning, no rule change)", "",
      "Labels: CheXbert (rrg) on cleaned text, as everywhere (R1). Raw steered reports, before merging.",
      "Per pathology, counted over the gated studies where that pathology was a steering target:",
      "correct add = baseline negative → steered positive, reference positive; wrong add = same but reference negative;",
      "harmful removal = baseline positive → steered negative, reference positive; helpful removal = same, reference negative.", ""]
for m in ("3b", "8b"):
    lam = sel[m]; LK = str(float(lam)); rows = {}
    for f in glob.glob(f"{W}/runs/{m}_val_pare/shard*of03/records.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[r["i"]] = r
    assert sorted(rows) == sorted(sub)
    gated = [i for i in sub if rows[i]["fired"]]
    changed = sum(rows[i]["texts"][LK] != rows[i]["baseline"] for i in gated)
    Bl = L.many([rows[i]["baseline"] for i in gated]); St = L.many([rows[i]["texts"][LK] for i in gated]); R = Y[gated]
    md += [f"## {m.upper()} (λ = {lam})", "",
           f"- Gated studies: {len(gated)} / {len(sub)} ({100 * len(gated) / len(sub):.1f}%).",
           f"- Steered report text differs from the baseline: {changed} / {len(gated)} ({100 * changed / len(gated):.1f}%).",
           f"- Any of the 14 CheXbert labels differs: {int((Bl != St).any(1).sum())} / {len(gated)}.", "",
           "| Pathology | target in (studies) | correct add | wrong add | harmful removal | helpful removal | net correct (add − harmful removal) |",
           "|---|---|---|---|---|---|---|"]
    for p in STEER_5:
        j = IDX[p]; t = np.array([p in rows[i]["fired"] for i in gated])
        b, s, r = Bl[t, j], St[t, j], R[t, j]
        ca = int(((b == 0) & (s == 1) & (r == 1)).sum()); wa = int(((b == 0) & (s == 1) & (r == 0)).sum())
        hr = int(((b == 1) & (s == 0) & (r == 1)).sum()); gr = int(((b == 1) & (s == 0) & (r == 0)).sum())
        md.append(f"| {p} | {int(t.sum())} | {ca} | {wa} | {hr} | {gr} | {ca - hr:+d} |")
    md.append("")
open(f"{PROJ}/results_midl/diag_steering_effect.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
