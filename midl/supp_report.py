"""Supplementary aggregates (comparisons, additions, gate rates) -> results_midl/supp_report.md and eval/gate_rates.json.
1. Every condition: Steer-5 (macro), All-13 (macro), Micro-14 with paired 95% CI vs baseline and vs PARE merged.
2. Additions vs baseline (labels turning positive) for PARE merged, mean shift, prompting, probe+template.
3. Gate rate and reference-positive rate per pathology, validation (400 subset and all 1,207) vs test.
4. Per-pathology F1 (Steer-5 labels) for baseline, PARE merged, mean shift, prompting, probe+template.
Also verifies that the supplement re-run reproduces every main metric exactly."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, W, STEER_5, IDX, load_manifest, findings_idx, val_subset, ref_labels

EV = f"{RES}/eval"; GJ = {}
NAMES = [("baseline", "Baseline"), ("pare_raw", "PARE raw"), ("pare_merged", "PARE merged"), ("mean_merged", "Mean shift"),
         ("random_merged", "Random shift"), ("nogate_merged", "No gate"), ("othermap_merged", "Other map"),
         ("prompt_merged", "Prompting"), ("probe_template", "Probe + template"), ("pare_alltoken_merged", "8B all-token probe")]
MET = [("macro_5", "Steer-5"), ("macro_13", "All-13"), ("micro_14", "Micro-14")]
md = ["# Supplementary aggregate results (test set, 2,255 studies with findings; validation where stated)", "",
      "Paired bootstrap 95% CI of the difference (5,000 resamples, seed 2027, resampling studies). `*` = CI excludes 0.",
      "Merged = the paper's merger (baseline report + appended steered sentences); controls are all merged.", ""]
fmtci = lambda c: f"{c['delta']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]{'*' if c['excludes_zero'] else ''}"
for m in ("8b", "3b"):
    S = json.load(open(f"{EV}/{m}_test_SUPP.json")); Mn = json.load(open(f"{EV}/{m}_test.json"))
    same = all(abs(S["metrics"][k][x] - Mn["metrics"][k][x]) < 1e-12 for k in Mn["metrics"] for x in ("macro_5", "macro_13", "micro_14"))
    same &= all(S["bootstrap"]["results"][k] == v for k, v in Mn["bootstrap"]["results"].items())
    B = S["bootstrap"]["results"]
    md += [f"## {m.upper()} (λ = {S['lam']}); supplement re-run reproduces the main file exactly: {'YES' if same else 'NO'}", "",
           "### 1. Aggregate F1", "", "| Condition | " + " | ".join(f"{n} | Δ vs baseline | Δ vs PARE merged" for _, n in MET) + " |",
           "|---" * (1 + 3 * len(MET)) + "|"]
    for k, n in NAMES:
        if k not in S["metrics"]: continue
        cells = []
        for x, _ in MET:
            vb = "—" if k == "baseline" else fmtci(B[f"{k}-vs-baseline"][x])
            vp = "—" if k == "pare_merged" else fmtci(B[f"{k}-vs-pare_merged"][x])
            cells += [f"{S['metrics'][k][x]:.3f}", vb, vp]
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md += ["", "### 2. Findings added relative to the baseline report (labels that turn positive)", "",
           "| Condition | added (Steer-5) | confirmed by reference | precision of additions | reference-negative flipped to positive | removed | added (14 labels) | precision (14) | ref-negative flipped (14) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, n in [("pare_merged", "PARE merged"), ("mean_merged", "Mean shift"), ("prompt_merged", "Prompting"),
                 ("probe_template", "Probe + template"), ("pare_raw", "PARE raw (for reference)")]:
        a5, a14 = S["additions_vs_baseline"][k]["steer5"], S["additions_vs_baseline"][k]["all14"]
        pr = lambda d: f"{d['precision_of_additions']:.3f}" if d["precision_of_additions"] is not None else "—"
        md.append(f"| {n} | {a5['n_added']} | {a5['n_confirmed']} | {pr(a5)} | {a5['n_ref_negative_flipped']} | {a5['n_removed']} | "
                  f"{a14['n_added']} | {pr(a14)} | {a14['n_ref_negative_flipped']} |")
    md += ["", "### 4. Per-pathology F1", "", "| Pathology | Baseline | PARE merged | Mean shift | Prompting | Probe + template |", "|---|---|---|---|---|---|"]
    for p in STEER_5:
        md.append(f"| {p} | " + " | ".join(f"{S['metrics'][k]['per_label'][p]['f1']:.3f}" for k in
                                         ("baseline", "pare_merged", "mean_merged", "prompt_merged", "probe_template")) + " |")
    md += ["", f"Merger actions (PARE): {S['conditions']['pare']['merger_actions']}", ""]

# 3. gate rate and reference-positive rate per pathology, validation vs test
va, te = load_manifest("val"), load_manifest("test")
sub, vf, tf = val_subset(va), findings_idx(va), findings_idx(te)
Yv, Yt = ref_labels("val", va), ref_labels("test", te)
md += ["## 3. Why the gate fires for ~65% of validation but ~90% of test studies", "",
       "Reference-positive rate = share of studies whose reference findings are CheXbert-positive for the pathology.", ""]
for m in ("8b", "3b"):
    fv, ft = {}, {}
    for f in glob.glob(f"{W}/runs/{m}_val_pare/shard*of03/records.jsonl"):
        for l in open(f): r = json.loads(l); fv[r["i"]] = r["fired"]
    for f in glob.glob(f"{W}/runs/{m}_test_pare/shard*of04/records.jsonl"):
        for l in open(f): r = json.loads(l); ft[r["i"]] = r["fired"]
    md += [f"### {m.upper()}", "", "| Pathology | gate rate val (400) | gate rate test | ref-positive val (400) | ref-positive val (all 1,207) | ref-positive test |",
           "|---|---|---|---|---|---|"]
    for p in STEER_5:
        j = IDX[p]
        md.append(f"| {p} | {np.mean([p in fv[i] for i in sub]):.3f} | {np.mean([p in ft[i] for i in tf]):.3f} | "
                  f"{Yv[sub, j].mean():.3f} | {Yv[vf, j].mean():.3f} | {Yt[tf, j].mean():.3f} |")
    anyv = np.mean([bool(fv[i]) for i in sub]); anyt = np.mean([bool(ft[i]) for i in tf])
    GJ[m] = dict(any_gate_val=float(anyv), any_gate_test=float(anyt), mean_fired_val=float(np.mean([len(fv[i]) for i in sub])),
                 mean_fired_test=float(np.mean([len(ft[i]) for i in tf])), gate_rate_val={p: float(np.mean([p in fv[i] for i in sub])) for p in STEER_5},
                 gate_rate_test={p: float(np.mean([p in ft[i] for i in tf])) for p in STEER_5})
    md += [f"| any pathology | {anyv:.3f} | {anyt:.3f} | {(Yv[sub][:, [IDX[p] for p in STEER_5]].max(1)).mean():.3f} | "
           f"{(Yv[vf][:, [IDX[p] for p in STEER_5]].max(1)).mean():.3f} | {(Yt[tf][:, [IDX[p] for p in STEER_5]].max(1)).mean():.3f} |",
           f"| mean number of fired pathologies | {np.mean([len(fv[i]) for i in sub]):.2f} | {np.mean([len(ft[i]) for i in tf]):.2f} | | | |", ""]
md += [f"Test cohort: {len(tf)} studies from {len({te[i]['subject_id'] for i in tf})} patients; validation subset: {len(sub)} studies "
       f"from {len({va[i]['subject_id'] for i in sub})} patients.", ""]
open(f"{RES}/supp_report.md", "w").write("\n".join(md) + "\n")
json.dump(GJ, open(f"{RES}/eval/gate_rates.json", "w"), indent=1)
print("written results_midl/supp_report.md;", sum(1 for l in md if l.startswith("|")), "table rows")
