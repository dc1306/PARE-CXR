"""Compares every number in RESULTS.md (earlier ISBI version) with the original evaluation re-run by this code
(results_midl/original/eval_2000_{8b,3b}.json). Aggregates only -> results_midl/0e_results_md_check.md.
A cell is 'exact' if it equals the JSON value formatted the same way, 'rounding' if it differs by one unit in the last
printed digit (e.g. .4955 printed as .495), otherwise 'MISMATCH'."""
import os, re, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import PROJ
RESULTS_MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RESULTS.md")
txt = open(RESULTS_MD).read()
secs = {"8b": txt.split("## CheXagent-8B")[1].split("## CheXagent-3B")[0], "3b": txt.split("## CheXagent-3B")[1]}
COLS = ["baseline", "raw", "merged", "probe_template"]
AGG = {"Steer-5 (macro)": "steer_5", "All-13 (macro)": "all_13", "Micro-14": "micro_14"}
num = lambda s: float(s.replace("−", "-"))
res, details = {"exact": 0, "rounding": 0, "MISMATCH": 0}, []
def cmp(where, printed, value, decimals, pct=False):
    v = value * (100 if pct else 1)
    f = f"{v:.{decimals}f}"
    p = num(printed)
    if abs(p - float(f)) < 1e-9: k = "exact"
    elif abs(p - v) <= 10 ** -decimals + 1e-9: k = "rounding"
    else: k = "MISMATCH"
    res[k] += 1
    if k != "exact": details.append(f"| {where} | {printed} | {v:.{decimals + 2}f} | {k} |")
for m, sec in secs.items():
    J = json.load(open(f"{PROJ}/results_midl/original/eval_2000_{m}.json")); M, CI = J["metrics"], J["bootstrap_ci"]
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) < 5 or cells[0] in ("Metric", "Label", "Pathology") or cells[0].startswith("---"):
            continue
        name = cells[0].replace("\\*", "").strip()
        if name in AGG:                                   # aggregate table
            key = AGG[name]
            for c, col in zip(cells[1:5], COLS):
                mm = re.match(r"([−\-]?\.\d+)(?: \(([+−\-]\.\d+), 95% CI ([−\-]?[\d.]+) to ([−\-]?[\d.]+) pp\))?", c)
                cmp(f"{m} {name} {col} value", mm.group(1), M[col][key], 3)
                if mm.group(2):
                    cmp(f"{m} {name} {col} delta", mm.group(2), M[col][key] - M["baseline"][key], 3)
                    cmp(f"{m} {name} {col} CI low", mm.group(3), CI[col][key]["lo"], 1, pct=True)
                    cmp(f"{m} {name} {col} CI high", mm.group(4), CI[col][key]["hi"], 1, pct=True)
        elif name in M["baseline"]["per_label"] and len(cells) == 6:   # per-label F1 table
            pl = lambda col: M[col]["per_label"][name]["f1"]
            for c, col in zip([cells[1], cells[2], cells[3], cells[5]], COLS):
                cmp(f"{m} F1 {name} {col}", c, pl(col), 3)
            cmp(f"{m} F1 {name} delta", cells[4], pl("merged") - pl("baseline"), 3)
        elif name in M["baseline"]["per_label"] and len(cells) == 5:   # sens / spec table
            for c, col in zip(cells[1:5], COLS):
                se, sp = [x.strip() for x in c.split("/")]
                cmp(f"{m} sens {name} {col}", se, M[col]["per_label"][name]["sens"], 2)
                cmp(f"{m} spec {name} {col}", sp, M[col]["per_label"][name]["spec"], 2)
total = sum(res.values())
md = ["# RESULTS.md checked cell by cell against the original evaluation (public code, 2,000-study cohort)", "",
      f"Cells checked: {total}. Exact: {res['exact']}. Off by one in the last printed digit (rounding): {res['rounding']}. "
      f"Mismatches: {res['MISMATCH']}.", ""]
if details:
    md += ["| cell | printed | value from evaluation | verdict |", "|---|---|---|---|"] + details
open(f"{PROJ}/results_midl/0e_results_md_check.md", "w").write("\n".join(md) + "\n")
print("\n".join(md[:3]))
print("CHECK_RESULTS_MD", "PASS" if res["MISMATCH"] == 0 else "FAIL")
