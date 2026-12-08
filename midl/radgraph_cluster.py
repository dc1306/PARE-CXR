"""Patient-clustered paired bootstrap (5,000, seed 2027) for RadGraph-F1 partial, from the cached annotations (no model
run) -> results_midl/radgraph_cluster.md and eval/radgraph_patient_ci.json. Aggregates only. Environment: pare-radgraph."""
import os, sys, json, pickle, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, W, load_manifest, clean
from radgraph.rewards import compute_reward
ann = pickle.load(open(f"{W}/eval_cache/radgraph_annotations.pkl", "rb")); key = lambda t: hashlib.sha256(t.encode()).hexdigest()
te = load_manifest("test")
ALLC = ["baseline", "pare_raw", "pare_merged", "nogate_merged", "mean_merged", "random_merged", "othermap_merged",
        "pare_alltoken_merged", "prompt_merged", "probe_template"]
NM = dict(nogate_merged="No gate", random_merged="Random shift", othermap_merged="Other map", pare_alltoken_merged="All-token probe",
          baseline="Baseline", pare_raw="PARE raw", pare_merged="PARE merged", mean_merged="Mean shift", prompt_merged="Prompting",
          probe_template="Probe + template")
md = ["", "## RadGraph-F1 (partial): patient-clustered vs study-level CIs", ""]; OUTJ = {}
for m in ("8b", "3b"):
    T = json.load(open(f"{CACHE}/{m}_test_texts.json")); idx = T["study_index"]
    R = [clean(te[i]["section_findings"] or "") for i in idx]; COND = [k for k in ALLC if k in T["texts"]]
    S = {}
    for k in COND:
        H = [clean(t or "") for t in T["texts"][k]]
        S[k] = np.array([compute_reward(ann[key(h)], ann[key(r)], "partial") if h and r else 0.0 for h, r in zip(H, R)])
    J = json.load(open(f"{RES}/eval/radgraph_{m}_test.json"))
    assert all(abs(S[k].mean() - J["mean"][k][1]) < 1e-9 for k in COND), "recomputed means differ from the saved run"
    subj = np.array([te[i]["subject_id"] for i in idx]); _, inv = np.unique(subj, return_inverse=True); G = inv.max() + 1
    PS = {k: np.bincount(inv, weights=v, minlength=G) for k, v in S.items()}; PN = np.bincount(inv, minlength=G)
    pairs = [(k, "baseline") for k in COND if k != "baseline"] + [(k, "pare_merged") for k in COND if k != "pare_merged"]
    rng = np.random.default_rng(2027); D = {p: [] for p in pairs}
    for _ in range(5000):
        w = np.bincount(rng.integers(0, G, G), minlength=G); nn = w @ PN
        mu = {k: (w @ PS[k]) / nn for k in COND}
        for x, y in pairs: D[(x, y)].append(mu[x] - mu[y])
    md += [f"### {m.upper()}", "", "| Comparison | Δ partial | study-level CI | patient-level CI | changes? |", "|---|---|---|---|---|"]
    for (x, y), d in D.items():
        c = J["ci"][f"{x}-vs-{y}"]; lo_s, hi_s = c["lo"][1], c["hi"][1]; lo, hi = np.percentile(d, [2.5, 97.5])
        ss, sp = lo_s > 0 or hi_s < 0, lo > 0 or hi < 0
        md.append(f"| {NM[x]} vs {NM[y]} | {c['delta'][1]:+.4f} | [{lo_s:+.4f}, {hi_s:+.4f}]{'*' if ss else ''} | "
                  f"[{lo:+.4f}, {hi:+.4f}]{'*' if sp else ''} | {'YES' if ss != sp else ''} |")
    md.append(""); OUTJ[m] = {f"{x}-vs-{y}": dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))) for (x, y), d in D.items()}
open(f"{RES}/radgraph_cluster.md", "w").write("\n".join(md) + "\n")
json.dump(OUTJ, open(f"{RES}/eval/radgraph_patient_ci.json", "w"), indent=1)
print("\n".join(md))
