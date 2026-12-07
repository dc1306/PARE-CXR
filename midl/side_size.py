"""RULES_extras X3 / plan 0g: rule-based side (laterality) and size/severity agreement on the TEST outputs, per pathology
and model, for baseline, PARE merged, mean shift, prompting and probe+template. Aggregates only ->
results_midl/side_size.md. Reads the per-study texts cached by evaluate_midl.py --supp (inside midl_work, never printed).

Rules (fixed before running): sentences split on . ; newline. A sentence mentions pathology p positively if it contains
p's keyword and none of the negation cues before the keyword. Side = {left, right} from 'left'/'right', both for
'bilateral'/'both'. Size = first of trace/small/tiny/minimal/mild -> small; moderate -> moderate; large/severe/extensive
-> large. Per study and pathology, side and size are the union / most severe over its positive sentences.
Agreement is computed over studies where BOTH reference and output mention p positively AND both state a side (or size)."""
import os, re, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, STEER_5, load_manifest, findings_idx

KEY = {"Atelectasis": r"atelecta", "Cardiomegaly": r"cardiomegaly|heart (?:size )?(?:is |appears )?(?:mildly |moderately |severely )?enlarged|enlarged (?:cardiac|heart)|cardiac (?:silhouette|size) (?:is )?(?:mildly |moderately |severely )?enlarged",
       "Consolidation": r"consolidat", "Edema": r"edema", "Pleural Effusion": r"effusion"}
NEG = r"\b(?:no|without|free of|negative for|resolved|resolution of|clear of|not)\b"
SIZE = [("small", r"\b(?:trace|small|tiny|minimal|mild|minimally|mildly)\b"), ("moderate", r"\b(?:moderate|moderately)\b"),
        ("large", r"\b(?:large|severe|severely|extensive|massive)\b")]
RANK = {"small": 0, "moderate": 1, "large": 2}

def parse(text, p):
    side, size, pos = set(), None, False
    for s in re.split(r"[.;\n]", (text or "").lower()):
        m = re.search(KEY[p], s)
        if not m or re.search(NEG, s[:m.start()]): continue
        pos = True
        if re.search(r"\b(?:bilateral|both|bibasilar|bibasal)\b", s): side |= {"left", "right"}
        if re.search(r"\bleft\b", s): side.add("left")
        if re.search(r"\bright\b", s): side.add("right")
        for name, rx in SIZE:
            if re.search(rx, s) and (size is None or RANK[name] > RANK[size]): size = name
    return pos, frozenset(side), size

COND = [("baseline", "Baseline"), ("pare_merged", "PARE merged"), ("mean_merged", "Mean shift"), ("prompt_merged", "Prompting"),
        ("probe_template", "Probe + template")]
te = load_manifest("test")
md = ["# Side / size agreement with the reference (test, rule-based; RULES_extras X3)", "",
      "Both positive = studies where reference and output both mention the pathology positively. Side/size agreement is over",
      "the studies where both also state a side (size); 'stated' = share of both-positive studies where the output states it",
      "while the reference does. Cardiomegaly has no side; its size column uses severity words.", ""]
for m in ("8b", "3b"):
    T = json.load(open(f"{W}/eval_cache/{m}_test_texts.json")); idx = T["study_index"]
    assert idx == findings_idx(te)
    R = [te[i]["section_findings"] for i in idx]
    md += [f"## {m.upper()}", "", "| Pathology | Condition | both positive | side: both stated | side agree | side stated by output | size: both stated | size agree | size stated by output |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in STEER_5:
        rp = [parse(t, p) for t in R]
        for k, n in COND:
            op = [parse(t, p) for t in T["texts"][k]]
            both = [(r, o) for r, o in zip(rp, op) if r[0] and o[0]]
            sd = [(r, o) for r, o in both if r[1] and o[1]]; sz = [(r, o) for r, o in both if r[2] and o[2]]
            rs = [(r, o) for r, o in both if r[1]]; rz = [(r, o) for r, o in both if r[2]]
            f = lambda num, den: f"{num / den:.3f}" if den else "—"
            md.append(f"| {p} | {n} | {len(both)} | {len(sd)} | {f(sum(r[1] == o[1] for r, o in sd), len(sd))} | "
                      f"{f(sum(bool(o[1]) for r, o in rs), len(rs))} | {len(sz)} | {f(sum(r[2] == o[2] for r, o in sz), len(sz))} | "
                      f"{f(sum(bool(o[2]) for r, o in rz), len(rz))} |")
    md.append("")
open(f"{PROJ}/results_midl/side_size.md", "w").write("\n".join(md) + "\n")
print("written results_midl/side_size.md")
