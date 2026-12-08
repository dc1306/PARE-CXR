"""Appendix statistics (patient bootstrap, probe, tertiles, per-label F1), aggregates only -> results_midl/summary_extras.md
1. Patient-clustered paired bootstrap (5,000, seed 2027) of every main F1 CI; list every significance mark that changes
   vs the study-level bootstrap.  2. Test probe AUROC per steered pathology; share of the baseline's false negatives the
   gate flags.  4. 14-label F1.  5. Additions per pathology and method.  6. CI of (top-tertile addition confirmation −
   baseline confirmation), 8B, study- and patient-level.  8. Wall-clock seconds per study from the run records."""
import os, sys, json, glob
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, MERGER, W, PROJ, STEER_5, L14, IDX, load_manifest

ALL_13 = [l for l in L14 if l != "No Finding"]
S5, A13 = [IDX[l] for l in STEER_5], [IDX[l] for l in ALL_13]
def summ(TP, FP, FN):                                     # identical to evaluate_midl.summ
    den = 2 * TP + FP + FN
    f1 = np.where(den > 0, 2 * TP / np.maximum(den, 1), 0.0)
    def micro(cols):
        t, fp, fn = TP[..., cols].sum(-1), FP[..., cols].sum(-1), FN[..., cols].sum(-1); d = 2 * t + fp + fn
        return np.where(d > 0, 2 * t / np.maximum(d, 1), 0.0)
    return dict(macro_5=f1[..., S5].mean(-1), macro_13=f1[..., A13].mean(-1), micro_14=micro(list(range(14))))
NAMES = dict(baseline="Baseline", pare_raw="PARE raw", pare_merged="PARE merged", mean_merged="Mean shift",
             random_merged="Random shift", nogate_merged="No gate", othermap_merged="Other map", prompt_merged="Prompting",
             probe_template="Probe + template", pare_alltoken_merged="All-token probe")
MET = dict(macro_5="Steer-5", macro_13="All-13", micro_14="Micro-14")
OJ = {}
te = load_manifest("test"); md = ["# Summary extras (test unless stated; aggregates only)", ""]
NB, SEED = 5000, 2027

for m in ("8b", "3b"):
    Z = np.load(f"{CACHE}/{m}_test_labels.npz"); ref = Z["ref"]
    idx = json.load(open(f"{CACHE}/{m}_test_texts.json"))["study_index"]; n = len(idx)
    S = json.load(open(f"{RES}/eval/{m}_test_SUPP.json"))
    conds = [k for k in NAMES if k in Z.files]
    # ---------- 1. patient-clustered bootstrap ----------
    subj = np.array([te[i]["subject_id"] for i in idx]); pats, inv = np.unique(subj, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(pats))]
    cnt = {k: (((ref == 1) & (Z[k] == 1)), ((ref == 0) & (Z[k] == 1)), ((ref == 1) & (Z[k] == 0))) for k in conds}
    # per-patient sums so a resample is a weighted sum
    PS = {k: tuple(np.stack([c[mm].sum(0) for mm in members]) for c in v) for k, v in cnt.items()}
    pairs = [(k, "baseline") for k in conds if k != "baseline"] + [(k, "pare_merged") for k in conds if k != "pare_merged"]
    rng = np.random.default_rng(SEED); D = {p: {x: [] for x in MET} for p in pairs}
    for _ in range(NB):
        w = np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))
        res = {k: summ(*(w @ a for a in PS[k])) for k in conds}
        for x, y in pairs:
            for t in MET: D[(x, y)][t].append(float(res[x][t] - res[y][t]))
    md += [f"## {m.upper()}", "", f"### 1. Patient-clustered bootstrap ({len(pats)} patients, {n} studies; 5,000 resamples, seed 2027)", "",
           "| Comparison | Metric | Δ | study-level 95% CI | patient-level 95% CI | significance changes? |", "|---|---|---|---|---|---|"]
    changes = []
    for (x, y), d in D.items():
        for t, tn in MET.items():
            c = S["bootstrap"]["results"][f"{x}-vs-{y}"][t]
            lo, hi = np.percentile(d[t], 2.5), np.percentile(d[t], 97.5); sig_p = lo > 0 or hi < 0
            OJ.setdefault(m, {}).setdefault("patient_ci", {}).setdefault(f"{x}-vs-{y}", {})[t] = dict(lo=float(lo), hi=float(hi))
            ch = "YES" if sig_p != c["excludes_zero"] else ""
            if ch: changes.append(f"{NAMES[x]} vs {NAMES[y]}, {tn}: {'significant → not' if c['excludes_zero'] else 'not → significant'}")
            md.append(f"| {NAMES[x]} vs {NAMES[y]} | {tn} | {c['delta']:+.3f} | [{c['lo']:+.3f}, {c['hi']:+.3f}]{'*' if c['excludes_zero'] else ''} | "
                      f"[{lo:+.3f}, {hi:+.3f}]{'*' if sig_p else ''} | {ch} |")
    md += ["", f"**Significance marks that change with patient clustering ({len(changes)}):** " + ("; ".join(changes) if changes else "none"), ""]
    # ---------- 2. probe AUROC and baseline false negatives flagged ----------
    rec = {}
    for f in glob.glob(f"{W}/runs/{m}_test_pare/shard*of04/records.jsonl"):
        for l in open(f): r = json.loads(l); rec[r["i"]] = r
    assert sorted(rec) == sorted(idx)
    base = Z["baseline"]
    md += ["### 2. Probe on test", "", "| Pathology | AUROC | baseline false negatives | flagged by gate | share flagged | gate rate on reference negatives |",
           "|---|---|---|---|---|---|"]
    for p in STEER_5:
        j = IDX[p]; sc = np.array([rec[i]["probe_scores"][p] for i in idx]); fl = np.array([p in rec[i]["fired"] for i in idx])
        fn = (ref[:, j] == 1) & (base[:, j] == 0)
        OJ[m].setdefault("probe", {})[p] = dict(auroc=float(roc_auc_score(ref[:, j], sc)), baseline_fn=int(fn.sum()), fn_flagged=int((fn & fl).sum()),
                                              gate_on_ref_neg=float(fl[ref[:, j] == 0].mean()))
        md.append(f"| {p} | {roc_auc_score(ref[:, j], sc):.3f} | {int(fn.sum())} | {int((fn & fl).sum())} | {(fn & fl).sum() / fn.sum():.3f} | "
                  f"{fl[ref[:, j] == 0].mean():.3f} |")
    md.append("")
    # ---------- 4. 14-label F1 ----------
    sh = ["baseline", "pare_raw", "pare_merged", "mean_merged", "prompt_merged", "probe_template"]
    md += ["### 4. Per-label F1 (14 labels)", "", "| Label | " + " | ".join(NAMES[k] for k in sh) + " |", "|---" * (len(sh) + 1) + "|"]
    for l in L14:
        md.append(f"| {l}{' *' if l in STEER_5 else ''} | " + " | ".join(f"{S['metrics'][k]['per_label'][l]['f1']:.3f}" for k in sh) + " |")
    md.append("")
    # ---------- 5. additions per pathology and method ----------
    ak = [k for k in conds if k != "baseline"]
    md += ["### 5. Added findings per pathology (labels turned positive vs baseline): added / confirmed (rate)", "",
           "| Method | " + " | ".join(STEER_5) + " | all Steer-5 |", "|---" * (len(STEER_5) + 2) + "|"]
    for k in ak:
        pp = S["additions_vs_baseline"][k]["per_pathology"]; a5 = S["additions_vs_baseline"][k]["steer5"]
        cell = lambda a, c: f"{a} / {c} ({c / a:.2f})" if a else "0"
        md.append(f"| {NAMES[k]} | " + " | ".join(cell(pp[p]["n_added"], pp[p]["n_confirmed"]) for p in STEER_5) +
                  f" | {cell(a5['n_added'], a5['n_confirmed'])} |")
    md.append("")
    # ---------- 6. top tertile minus baseline confirmation (both models; 8B requested) ----------
    mer = Z["pare_merged"]; thr = json.load(open(f"{W}/refit/fit_{m}.json"))["thresholds"]
    add_s, add_c, add_u = [], [], []
    for r_i, i in enumerate(idx):
        for p in STEER_5:
            j = IDX[p]
            if mer[r_i, j] == 1 and base[r_i, j] == 0 and p in rec[i]["fired"]:
                add_s.append(rec[i]["probe_scores"][p]); add_c.append(int(ref[r_i, j] == 1)); add_u.append(r_i)
    add_s, add_c, add_u = map(np.array, (add_s, add_c, add_u)); q = np.quantile(add_s, 2 / 3); top = add_s >= q
    # per-study sums: top additions, top confirmed, baseline positives, baseline confirmed (Steer-5)
    ta = np.bincount(add_u[top], minlength=n); tc = np.bincount(add_u[top], weights=add_c[top], minlength=n)
    bp = (base[:, S5] == 1).sum(1); bc = ((base[:, S5] == 1) & (ref[:, S5] == 1)).sum(1)
    obs = tc.sum() / ta.sum() - bc.sum() / bp.sum()
    md += [f"### 6. Top-tertile addition confirmation minus baseline confirmation (probe ≥ {q:.2f}, fixed)", "",
           f"Observed: {tc.sum() / ta.sum():.3f} − {bc.sum() / bp.sum():.3f} = {obs:+.3f}", ""]
    for unit, groups in (("study", [np.array([k]) for k in range(n)]), ("patient", members)):
        G = np.array([[ta[g].sum(), tc[g].sum(), bp[g].sum(), bc[g].sum()] for g in groups])
        rng = np.random.default_rng(SEED); d = []
        for _ in range(NB):
            s = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) @ G
            d.append(s[1] / s[0] - s[3] / s[2])
        lo, hi = np.percentile(d, [2.5, 97.5])
        OJ[m].setdefault("top_tertile", dict(cut=float(q), top_rate=float(tc.sum() / ta.sum()), top_n=int(ta.sum()), baseline_rate=float(bc.sum() / bp.sum()),
                                             diff=float(obs)))[f"{unit}_ci"] = [float(lo), float(hi)]
        md.append(f"- {unit}-level 95% CI: [{lo:+.3f}, {hi:+.3f}]{' (excludes 0)' if lo > 0 or hi < 0 else ' (includes 0)'}")
    md += ["- Note: the tertile cut is chosen after seeing the test data, so this is descriptive, not a tested claim.", ""]
    # ---------- 8. wall-clock ----------
    md += ["### 8. Wall-clock seconds per study (from run records; GPUs are shared, so indicative only)", "",
           "| Run | studies | mean s | median s | GPUs used |", "|---|---|---|---|---|"]
    runs = [("PARE (probe pass + steered generation when gated)", f"{W}/runs/{m}_test_pare/shard*of04"),
            ("Prompting (probe pass + one generation when gated)", f"{W}/runs/{m}_test_prompt/shard*of04")]
    if m == "8b": runs.insert(0, ("Baseline generation (8B regeneration run)", f"{W}/refit/8b/test/shard*of03"))
    for name, pat in runs:
        secs, gpus = [], set()
        for d in glob.glob(pat):
            for f in glob.glob(f"{d}/*.jsonl"):
                for l in open(f):
                    r = json.loads(l)
                    if "sec" in r: secs.append(r["sec"])
            for c in glob.glob(f"{d}/config*.json"):
                cj = json.load(open(c))
                for s in cj.get("starts", [cj]): gpus.add(str(s.get("gpu", s.get("gpu_name", "?"))))
        if secs: md.append(f"| {name} | {len(secs)} | {np.mean(secs):.1f} | {np.median(secs):.1f} | {', '.join(sorted(gpus))[:80]} |")
    if m == "3b": md.append("| Baseline generation | — | — | — | not timed (baseline reports reused from the original 3B run) |")
    gated = [rec[i]["sec"] for i in idx if rec[i]["fired"]]; ung = [rec[i]["sec"] for i in idx if not rec[i]["fired"]]
    md += ["", f"PARE, gated studies: median {np.median(gated):.1f} s (n={len(gated)}); not gated (probe pass only, baseline kept): "
           f"median {np.median(ung):.1f} s (n={len(ung)}).", ""]

open(f"{RES}/summary_extras.md", "w").write("\n".join(md) + "\n")
json.dump(OJ, open(f"{RES}/eval/summary_extras.json", "w"), indent=1)
print("written results_midl/summary_extras.md;", sum(l.startswith("|") for l in md), "table rows")
