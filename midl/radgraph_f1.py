"""RULES_extras X3: RadGraph-F1 (local model, radgraph-xl via the `radgraph` package) on the TEST outputs vs the reference
findings, for baseline, PARE raw, PARE merged, mean shift, prompting, probe+template. Each unique text is annotated once
(cache inside midl_work); rewards with the package's compute_reward (simple / partial / complete). Paired bootstrap
(5,000, seed 2027, by study) of the difference vs baseline and vs PARE merged. Aggregates only -> results_midl/radgraph.md
usage: radgraph_f1.py --model {8b,3b}   (run with midl_work/env_radgraph/bin/python)"""
import os, sys, json, argparse, pickle, time, hashlib
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["8b", "3b"]); a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, MERGER, W, PROJ
os.environ.setdefault("HF_HOME", f"{W}/env_radgraph_cache/hf")
from radgraph import RadGraph
from radgraph.rewards import compute_reward

T = json.load(open(f"{CACHE}/{a.model}_test_texts.json"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_manifest, clean
te = load_manifest("test"); R = [clean(te[i]["section_findings"] or "") for i in T["study_index"]]
ALLC = ["baseline", "pare_raw", "pare_merged", "nogate_merged", "mean_merged", "random_merged", "othermap_merged",
        "pare_alltoken_merged", "prompt_merged", "probe_template"]
COND = [k for k in ALLC if k in T["texts"]]
H = {k: [clean(t or "") for t in T["texts"][k]] for k in COND}
n = len(R); assert all(len(v) == n for v in H.values())

ACACHE = f"{W}/eval_cache/radgraph_annotations.pkl"   # shared annotation cache (keyed by text hash)
ann = pickle.load(open(ACACHE, "rb")) if os.path.exists(ACACHE) else {}
key = lambda t: hashlib.sha256(t.encode()).hexdigest()
todo = sorted({t for t in R + [x for v in H.values() for x in v] if t and key(t) not in ann})
print(f"{a.model}: {n} studies, {len(todo)} texts to annotate", flush=True)
rg = RadGraph(model_type="radgraph-xl", model_cache_dir=f"{W}/env_radgraph_cache/models",
              tokenizer_cache_dir=f"{W}/env_radgraph_cache/hf")
t0 = time.time()
for s in range(0, len(todo), 256):
    chunk = todo[s:s + 256]; out = rg(chunk)
    for j, t in enumerate(chunk): ann[key(t)] = out[str(j)]
    pickle.dump(ann, open(ACACHE + ".tmp", "wb")); os.replace(ACACHE + ".tmp", ACACHE)
    print(f"  annotated {s + len(chunk)}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)

def scores(hyps):
    out = np.zeros((n, 3))
    for i, (h, r) in enumerate(zip(hyps, R)):
        if h and r: out[i] = compute_reward(ann[key(h)], ann[key(r)], "all")
    return out                                                  # columns: simple, partial, complete
S = {k: scores(v) for k, v in H.items()}
rng = np.random.default_rng(2027); NB = 5000
pairs = [(k, "baseline") for k in COND if k != "baseline"] + [(k, "pare_merged") for k in COND if k != "pare_merged"]
boot = {p: [] for p in pairs}
for _ in range(NB):
    ii = rng.integers(0, n, n)
    for x, y in pairs: boot[(x, y)].append(S[x][ii].mean(0) - S[y][ii].mean(0))
res = dict(model=a.model, n=n, model_type="radgraph-xl", levels=["simple", "partial", "complete"],
           mean={k: S[k].mean(0).tolist() for k in COND},
           ci={f"{x}-vs-{y}": dict(delta=(S[x].mean(0) - S[y].mean(0)).tolist(),
                                   lo=np.percentile(np.array(v), 2.5, axis=0).tolist(),
                                   hi=np.percentile(np.array(v), 97.5, axis=0).tolist()) for (x, y), v in boot.items()},
           empty_outputs={k: int(sum(not t for t in v)) for k, v in H.items()}, created=time.strftime("%Y-%m-%d %H:%M"))
os.makedirs(f"{RES}/eval", exist_ok=True)
json.dump(res, open(f"{RES}/eval/radgraph_{a.model}_test.json", "w"), indent=1)
NM = dict(nogate_merged="No gate", random_merged="Random shift", othermap_merged="Other map", pare_alltoken_merged="All-token probe",
          baseline="Baseline", pare_raw="PARE raw", pare_merged="PARE merged", mean_merged="Mean shift",
          prompt_merged="Prompting", probe_template="Probe + template")
f = lambda c, j: f"{c['delta'][j]:+.4f} [{c['lo'][j]:+.4f}, {c['hi'][j]:+.4f}]{'*' if c['lo'][j] > 0 or c['hi'][j] < 0 else ''}"
md = [f"## {a.model.upper()} (radgraph-xl, {n} test studies; paired bootstrap 5,000, seed 2027; * = CI excludes 0)", "",
      "| Condition | RG-F1 simple | RG-F1 partial | RG-F1 complete | Δ partial vs baseline | Δ partial vs PARE merged |", "|---|---|---|---|---|---|"]
for k in COND:
    m_ = res["mean"][k]
    md.append(f"| {NM[k]} | {m_[0]:.4f} | {m_[1]:.4f} | {m_[2]:.4f} | {'—' if k == 'baseline' else f(res['ci'][f'{k}-vs-baseline'], 1)} | "
              f"{'—' if k == 'pare_merged' else f(res['ci'][f'{k}-vs-pare_merged'], 1)} |")
open(f"{RES}/radgraph_{a.model}.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
