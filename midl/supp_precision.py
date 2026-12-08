"""Darsh's follow-up (2026-12-07), test, aggregates only; appended to results_midl/supp_report.md.
A. Context: precision of the BASELINE's own positive Steer-5 labels (share confirmed by the reference), pooled and per
   pathology, next to the precision of PARE merged's additions per pathology.
B. PARE merged: precision of appended findings (label 0 in baseline -> 1 in merged) on FIRED pathologies, split by the
   probe probability: pooled tertiles over all such additions, and per-pathology tertiles. Additions on pathologies the
   gate did not fire (side effects of steering another pathology) are counted separately.
Uses the cached labels from evaluate_midl.py --supp and the probe scores stored in the PARE test records."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, MERGER, W, PROJ, STEER_5, IDX

PJ = {}
md = ["", "## 5. Precision context (follow-up request)", "",
      "Precision = share of positive labels (or additions) that the reference findings also mark positive.", ""]
for m in ("8b", "3b"):
    Z = np.load(f"{CACHE}/{m}_test_labels.npz"); ref, base, mer = Z["ref"], Z["baseline"], Z["pare_merged"]
    idx = json.load(open(f"{CACHE}/{m}_test_texts.json"))["study_index"]
    S = json.load(open(f"{RES}/eval/{m}_test_SUPP.json"))["additions_vs_baseline"]["pare_merged"]["per_pathology"]
    rec = {}
    for f in glob.glob(f"{W}/runs/{m}_test_pare/shard*of04/records.jsonl"):
        for l in open(f): r = json.loads(l); rec[r["i"]] = r
    assert sorted(rec) == sorted(idx)
    thr = json.load(open(f"{W}/refit/fit_{m}.json"))["thresholds"]
    md += [f"### {m.upper()}", "", "**A. Baseline's own positive labels vs PARE merged's additions**", "",
           "| Pathology | baseline positives | baseline precision | PARE additions | addition precision |", "|---|---|---|---|---|"]
    tb = tc = 0
    for p in STEER_5:
        j = IDX[p]; bp = int((base[:, j] == 1).sum()); bc = int(((base[:, j] == 1) & (ref[:, j] == 1)).sum()); tb += bp; tc += bc
        a = S[p]
        PJ.setdefault(m, {}).setdefault("baseline_precision", {})[p] = dict(n=bp, confirmed=bc)
        md.append(f"| {p} | {bp} | {bc / bp:.3f} | {a['n_added']} | {a['n_confirmed'] / a['n_added']:.3f} |" if bp and a["n_added"] else
                  f"| {p} | {bp} | {bc / bp if bp else float('nan'):.3f} | {a['n_added']} | — |")
    ta = sum(S[p]["n_added"] for p in STEER_5); tca = sum(S[p]["n_confirmed"] for p in STEER_5)
    PJ[m]["baseline_precision"]["ALL"] = dict(n=tb, confirmed=tc)
    md += [f"| **all Steer-5** | {tb} | {tc / tb:.3f} | {ta} | {tca / ta:.3f} |", ""]
    # B. additions by probe confidence
    rows = []                                                # (pathology, score, margin, confirmed, fired)
    for r_i, i in enumerate(idx):
        R = rec[i]
        for p in STEER_5:
            j = IDX[p]
            if mer[r_i, j] == 1 and base[r_i, j] == 0:
                rows.append((p, R["probe_scores"][p], R["probe_scores"][p] - thr[p], int(ref[r_i, j] == 1), p in R["fired"]))
    fired = [x for x in rows if x[4]]; side = [x for x in rows if not x[4]]
    sc = np.array([x[1] for x in fired]); cf = np.array([x[3] for x in fired])
    q = np.quantile(sc, [1 / 3, 2 / 3])
    md += [f"**B. PARE merged additions by probe confidence** ({len(fired)} additions on fired pathologies; "
           f"{len(side)} on non-fired pathologies, precision {np.mean([x[3] for x in side]) if side else float('nan'):.3f})", "",
           "| Probe probability (pooled tertiles) | additions | confirmed | precision |", "|---|---|---|---|"]
    for lo, hi, name in [(-1, q[0], f"low (< {q[0]:.2f})"), (q[0], q[1], f"middle ({q[0]:.2f}–{q[1]:.2f})"), (q[1], 2, f"high (≥ {q[1]:.2f})")]:
        k = (sc >= lo) & (sc < hi) if name.startswith(("low", "middle")) else (sc >= lo)
        PJ[m].setdefault("tertiles_pooled", []).append(dict(name=name.split(" ")[0], lo=float(max(lo, 0)), n=int(k.sum()), confirmed=int(cf[k].sum())))
        md.append(f"| {name} | {int(k.sum())} | {int(cf[k].sum())} | {cf[k].mean():.3f} |")
    md += ["", "| Pathology (threshold) | low tertile: n / precision | middle | high |", "|---|---|---|---|"]
    for p in STEER_5:
        s = np.array([x[1] for x in fired if x[0] == p]); c = np.array([x[3] for x in fired if x[0] == p])
        if len(s) < 3: md.append(f"| {p} ({thr[p]:.2f}) | {len(s)} additions | | |"); continue
        qq = np.quantile(s, [1 / 3, 2 / 3]); ks = [s < qq[0], (s >= qq[0]) & (s < qq[1]), s >= qq[1]]
        PJ[m].setdefault("tertiles_by_pathology", {})[p] = [dict(n=int(k.sum()), confirmed=int(c[k].sum())) for k in ks]
        md.append(f"| {p} ({thr[p]:.2f}) | " + " | ".join(f"{int(k.sum())} / {c[k].mean():.3f}" for k in ks) + " |")
    md.append("")
open(f"{RES}/supp_report.md", "a").write("\n".join(md) + "\n")
json.dump(PJ, open(f"{RES}/eval/supp_precision.json", "w"), indent=1)
print("\n".join(md))
