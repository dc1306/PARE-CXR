"""Old (merger v1) vs new (merger v2, RULES_extras X4) side by side, aggregates only -> results_midl/merger_fix/v1_vs_v2.md
Every condition x metric (value, Δ vs baseline with CI, Δ vs PARE merged with CI), additions/confirmation, RadGraph-F1
partial, top-tertile analysis line, patient-level significance changes, merger actions."""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJ
V1, V2 = f"{PROJ}/results_midl/v1_merger_archive", f"{PROJ}/results_midl"
NAMES = dict(baseline="Baseline", pare_raw="PARE raw", pare_merged="PARE merged", mean_merged="Mean shift",
             random_merged="Random shift", nogate_merged="No gate", othermap_merged="Other map", prompt_merged="Prompting",
             probe_template="Probe + template", pare_alltoken_merged="All-token probe")
MET = dict(macro_5="Steer-5", macro_13="All-13", micro_14="Micro-14")
ci = lambda c: f"{c['delta']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]{'*' if c['excludes_zero'] else ''}"
md = ["# Merger v1 (as evaluated before 2026-12-08) vs merger v2 (fixed splitter), test set", "",
      "Raw and probe+template do not use the splitter, so they must be identical in v1 and v2 (checked below).", ""]
for m in ("8b", "3b"):
    A, B = json.load(open(f"{V1}/eval/{m}_test_SUPP.json")), json.load(open(f"{V2}/eval/{m}_test_SUPP.json"))
    same = all(A["metrics"][k][x] == B["metrics"][k][x] for k in ("baseline", "pare_raw", "probe_template") for x in MET)
    md += [f"## {m.upper()} (λ = {B['lam']}; merger recorded in v2 file: {B.get('merger')}); raw/baseline/template identical: "
           f"{'YES' if same else 'NO'}", ""]
    for x, xn in MET.items():
        md += [f"### {xn}", "", "| Condition | v1 value | v2 value | v1 Δ vs baseline | v2 Δ vs baseline | v1 Δ vs PARE merged | v2 Δ vs PARE merged |",
               "|---|---|---|---|---|---|---|"]
        for k, n in NAMES.items():
            if k not in B["metrics"]: continue
            cb = lambda J: "—" if k == "baseline" else ci(J["bootstrap"]["results"][f"{k}-vs-baseline"][x])
            cp = lambda J: "—" if k == "pare_merged" else ci(J["bootstrap"]["results"][f"{k}-vs-pare_merged"][x])
            md.append(f"| {n} | {A['metrics'][k][x]:.3f} | {B['metrics'][k][x]:.3f} | {cb(A)} | {cb(B)} | {cp(A)} | {cp(B)} |")
        md.append("")
    md += ["### Additions relative to the baseline (Steer-5): added / precision / reference-negative flipped", "",
           "| Condition | v1 | v2 |", "|---|---|---|"]
    for k in ("pare_merged", "mean_merged", "random_merged", "nogate_merged", "othermap_merged", "prompt_merged", "probe_template", "pare_alltoken_merged"):
        if k not in B["additions_vs_baseline"]: continue
        f = lambda J: (lambda d: f"{d['n_added']} / {d['precision_of_additions']:.3f} / {d['n_ref_negative_flipped']}" if d["n_added"] else "0")(
            J["additions_vs_baseline"][k]["steer5"])
        md.append(f"| {NAMES[k]} | {f(A)} | {f(B)} |")
    md += ["", f"Merger actions PARE v1: {A['conditions']['pare']['merger_actions']}",
           f"Merger actions PARE v2: {B['conditions']['pare']['merger_actions']}", ""]
    for fn, title in ((f"radgraph_{m}.md", "RadGraph-F1"),):
        for tag, base in (("v1", V1), ("v2", V2)):
            p = f"{base}/{fn}"
            if os.path.exists(p):
                rows = [l for l in open(p) if l.startswith("| ") and not l.startswith("| Condition")]
                md += [f"**{title} ({tag})**", "", "| Condition | simple | partial | complete | Δ partial vs baseline | Δ partial vs PARE merged |",
                       "|---|---|---|---|---|---|"] + [r.rstrip() for r in rows] + [""]
for tag, base in (("v1", V1), ("v2", V2)):
    p = f"{base}/summary_extras.md"
    if os.path.exists(p):
        t = open(p).read()
        ch = re.findall(r"\*\*Significance marks that change with patient clustering \((\d+)\):\*\* ([^\n]*)", t)
        md += [f"**Patient-level significance changes ({tag}; 8B then 3B):** " + " | ".join(f"{a}: {b}" for a, b in ch),
               f"**Top-tertile minus baseline confirmation ({tag}):** " + " | ".join(
                   re.findall(r"Observed: ([^\n]*)", t)) + " ; CIs: " + " | ".join(re.findall(r"- (?:study|patient)-level 95% CI: ([^\n]*)", t)), ""]
os.makedirs(V2, exist_ok=True)
open(f"{PROJ}/results_midl/merger_fix/v1_vs_v2.md", "w").write("\n".join(md) + "\n")
print("written results_midl/merger_fix/v1_vs_v2.md;", sum(l.startswith("|") for l in md), "table rows")
