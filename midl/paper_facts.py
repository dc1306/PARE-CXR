"""Paper-value checks and compute cost (aggregates only) -> results_midl/paper_facts.md
Counts studies, tokens, maps, fitted values, training-partition share; GPU time of training-report generation +
feature extraction (8B; per-study seconds in the run records and wall-clock from file times), and probe/map fitting
(fit json 'created' = start, file time = end)."""
import os, sys, json, glob, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, STEER_5, L14, IDX, load_manifest, findings_idx, ref_labels, mimic_split_csv

md = ["# Paper facts (verified from files; aggregates only)", ""]
tr, va = load_manifest("train"), load_manifest("val")
ntr, nva = len(findings_idx(tr)), len(findings_idx(va))
sp = pd.read_csv(mimic_split_csv()).drop_duplicates("study_id")
n_off = sp["split"].value_counts().to_dict()
md += [f"- Training studies with findings: {ntr} (manifest {len(tr)} studies)", f"- Validation studies with findings: {nva} (manifest {len(va)})",
       f"- Official split, unique studies: {n_off}",
       f"- Share of the official training partition: with findings {ntr / n_off['train']:.2%}; whole training manifest {len(tr) / n_off['train']:.2%}", ""]
for m in ("8b", "3b"):
    C = pickle.load(open(f"{W}/refit/components_{m}.pkl", "rb")); F = json.load(open(f"{W}/refit/fit_{m}.json"))
    cnt = lambda d: sum(int(np.asarray(v).size) for v in d.values() if hasattr(v, "__len__") or np.isscalar(v))
    maps = sum(cnt(mp) for mp in C["monge_maps"].values())
    pr = sum(int(p.coef_.size + p.intercept_.size) for p in C["probes"].values())
    sc = int(C["sc_probe"].mean_.size + C["sc_probe"].scale_.size)
    per = {k: int(np.asarray(v).size) for k, v in next(iter(C["monge_maps"].values())).items()}
    md += [f"## {m.upper()}", f"- visual tokens per study: {C['n_vis']}; hidden size {C['hidden']}",
           f"- transport maps in the components file: {len(C['monge_maps'])} ({', '.join(C['monge_maps'])})",
           f"- fitted values: maps {maps:,} (per map {per}); probes {pr:,}; probe scaler {sc:,}; thresholds {len(C['thresholds'])}; "
           f"total {maps + pr + sc + len(C['thresholds']):,}"]
    # how many of the 14 labels would qualify under the >=50 TP and >=50 FN rule (training, refit labels)
    Y = ref_labels("train", tr)[findings_idx(tr)]
    lab = glob.glob(f"{W}/refit/model_labels_train_{m}_*.npy") or glob.glob(f"{W}/refit/model_labels_train_{m}.npy")
    ym = np.load(sorted(lab)[0])
    ok = [l for l in L14 if ((Y[:, IDX[l]] == 1) & (ym[:, IDX[l]] == 1)).sum() >= 50 and ((Y[:, IDX[l]] == 1) & (ym[:, IDX[l]] == 0)).sum() >= 50]
    md += [f"- labels with >=50 TP and >=50 FN on training (refit labels): {len(ok)} of 14 (missing: {[l for l in L14 if l not in ok]})",
           f"- TP/FN used per steered map: {F['tp_fn']}"]
    t0 = time.mktime(time.strptime(F["created"], "%Y-%m-%d %H:%M:%S")); t1 = os.path.getmtime(f"{W}/refit/components_{m}.pkl")
    md.append(f"- probe + map fitting (CPU, incl. CheXbert labelling of training reports if not cached): {(t1 - t0) / 60:.1f} min")
    md.append("")
# 8B training generation + feature extraction
secs, spans = [], []
for d in sorted(glob.glob(f"{W}/refit/8b/train/shard*")):
    for f in glob.glob(f"{d}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if "sec" in r: secs.append(r["sec"])
    starts = [json.load(open(c)).get("date") for c in glob.glob(f"{d}/config_start*.json")]
    starts = [time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S")) for s in starts if s]
    ends = [os.path.getmtime(f) for f in glob.glob(f"{d}/*")]
    if starts and ends: spans.append(max(ends) - min(starts))
vs = []
for d in sorted(glob.glob(f"{W}/refit/8b/val/shard*")):
    for f in glob.glob(f"{d}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if "sec" in r: vs.append(r["sec"])
md += ["## Compute (8B regeneration; 3B training reports and features were reused from the original run, not re-timed)",
       f"- training: {len(secs)} studies, report generation + feature extraction {sum(secs) / 3600:.1f} GPU-hours "
       f"(mean {np.mean(secs):.1f} s/study); wall-clock per shard {', '.join(f'{s / 3600:.1f} h' for s in spans)} "
       f"({len(spans)} shards in parallel, one GPU each, shared GPUs)" if secs else "- training: no timing records found",
       f"- validation features (no generation): {len(vs)} studies, {sum(vs) / 3600:.2f} GPU-hours" if vs else "- validation: no timing records", ""]
open(f"{PROJ}/results_midl/paper_facts.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
