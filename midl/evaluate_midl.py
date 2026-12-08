"""ONE evaluation for the MIDL test runs of one model (RULES R1, R6, R8, A2, A3). Prints aggregates only.
Writes results_midl/eval/<model>_test.json (numbers only). Tables come from make_tables.py, checked by check_tables.py.

usage: evaluate_midl.py --model {8b,3b} [--allow_partial 0]
- Test outputs are read only if midl_work/AUDIT_PASSED exists and RULES.md matches its frozen hash.
- Study set = all 2,255 test studies with findings, in manifest order; every condition is asserted to cover exactly
  this set (no duplicates); a failed/empty generation is an output (empty text -> all labels 0), never dropped.
- Reference labels = CheXbert rrg on clean(findings).lower() (common.ref_labels, R1); predictions = the same function.
- Raw: steered text where the study was steered, else the baseline. Merged: paper merger safe_merge_negation_aware
  (unchanged, A2). Probe+template: as 09_evaluate.py (same gate, same baseline conditions).
- Metrics: per-label F1/sens/spec/counts; macro-F1 and micro-F1 over Steer-5 and over 14 labels, macro over All-13.
  Paired study-level bootstrap, 5,000 resamples, seed 2027, every condition vs baseline and controls vs PARE merged.
"""
import os, sys, json, glob, hashlib, argparse, time, importlib.util
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, MERGER, REPO, W, D3B, PROJ, STEER_5, L14, IDX, clean, load_manifest, findings_idx, ref_labels, file_hash

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["8b", "3b"])
ap.add_argument("--allow_partial", type=int, default=0)        # 1 = progress preview only, never for the paper
ap.add_argument("--dryrun_val", type=int, default=0)           # 1 = pipeline test on the validation λ-selection runs
ap.add_argument("--supp", type=int, default=0)                 # 1 = same evaluation + extra pairs, addition counts, cached labels/texts (new file)
a = ap.parse_args()
if a.allow_partial and not a.dryrun_val:
    sys.exit("--allow_partial is only allowed with --dryrun_val (no test metrics before the runs are complete)")
MAX_ERR_RATE = 0.005                    # RULES R12: more failed generations than this in any condition = stop
RULES = f"{PROJ}/results_midl/RULES.md"
SPLIT = "val" if a.dryrun_val else "test"
RH = hashlib.sha256(open(RULES, "rb").read()).hexdigest()
if SPLIT == "test":
    if not os.path.exists(f"{W}/AUDIT_PASSED"): sys.exit("blocked: audit not passed")
    if RH != open(f"{W}/RULES.sha256").read().split()[0]:
        sys.exit("blocked: RULES.md changed since it was frozen")

ALL_13 = [l for l in L14 if l != "No Finding"]
S5, A13 = [IDX[l] for l in STEER_5], [IDX[l] for l in ALL_13]
BOOT_N, BOOT_SEED = 5000, 2027
TEMPLATES = {"Atelectasis": "There is atelectasis.", "Cardiomegaly": "The heart is enlarged.",
             "Consolidation": "There is consolidation.", "Edema": "There is pulmonary edema.",
             "Pleural Effusion": "There is a pleural effusion."}                 # identical to 09_evaluate.py
CONDS = ["pare", "mean", "random", "nogate", "othermap", "prompt"] + (["pare_alltoken"] if a.model == "8b" else [])
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
SPLITTER = sm._split_sentences_v2 if MERGER == "v2" else None          # RULES_extras X4; v1 = original splitter

man = load_manifest(SPLIT)
if SPLIT == "test":
    idx = findings_idx(man); assert len(idx) == 2255, len(idx)
else:
    from common import val_subset
    idx = val_subset(man)
sids = [man[i]["study_id"] for i in idx]
lam = json.load(open(f"{W}/selection/selected_lambda.json"))[a.model]; LK = str(float(lam))
comp_hash = hashlib.sha256(open(f"{W}/refit/components_{a.model}.pkl", "rb").read()).hexdigest()[:16]
out = dict(model=a.model, split=SPLIT, lam=lam, n=len(idx), created=time.strftime("%Y-%m-%d %H:%M:%S"), comp_sha256=comp_hash,
           rules_sha256=RH, partial=bool(a.allow_partial))

# ---------- baseline (R9 reuse rule; never the old 8B baseline) ----------
base = {}
if SPLIT == "val":                       # dry run: the unsteered report generated in the same validation run
    for f in glob.glob(f"{W}/runs/{a.model}_val_pare/shard*of03/records.jsonl"):
        for l in open(f):
            r = json.loads(l); base[r["i"]] = (r["study_id"], r["baseline"] or "")
    out["baseline_source"] = "validation selection runs (dry run)"
elif a.model == "8b":
    cs = [json.load(open(f)) for f in glob.glob(f"{W}/refit/8b/test/shard*/config_start_*.json")]
    assert cs and all(c["args"]["generate"] == 1 and c["args"]["limit"] == 0 for c in cs), "8B baseline pass settings"
    assert len({c["args"]["nshards"] for c in cs}) == 1 and len({c["env_lock"] for c in cs}) == 1, "8B baseline pass mixed"
    out["baseline_pass_starts"] = [dict(commit=c["commit"], dirty=c["dirty"], env_lock=c["env_lock"], date=c["date"]) for c in cs]
    for f in glob.glob(f"{W}/refit/8b/test/shard*/records.jsonl"):
        for l in open(f):
            r = json.loads(l); assert r["i"] not in base; base[r["i"]] = (r["study_id"], r["candidate_findings"] or "")
    out["baseline_source"] = "midl_work/refit/8b/test (regenerated 8B pass)"
else:
    saved = json.load(open(f"{D3B}/baseline_reports.json"))["results"]
    by = {}
    for r in saved:
        assert r["study_id"] not in by; by[r["study_id"]] = r.get("candidate_findings") or ""
    for i in idx: base[i] = (man[i]["study_id"], by[man[i]["study_id"]])      # matched by study id
    out["baseline_source"] = "pare_13_3b/baseline_reports.json (0d: reproduced exactly)"
assert all(i in base and base[i][0] == man[i]["study_id"] for i in idx), "baseline does not cover the test set"
B = [base[i][1] for i in idx]


# ---------- condition runs ----------
FIXED_SEEN, STARTS, SETTINGS = {}, [], {}
START_KEYS = ("commit", "dirty", "torch", "cudnn_deterministic", "cudnn_benchmark", "tf32_matmul", "helpers_sha256")


def load_run(cond):
    name = f"{a.model}_{SPLIT}_{cond}"
    dirs = sorted(glob.glob(f"{W}/runs/{name}/shard*"))
    if SPLIT == "val":
        dirs = [d for d in dirs if d.endswith("of03")]
    rows, nsh = {}, set()
    for d in dirs:
        full_cfg = json.load(open(f"{d}/config.json")); c = full_cfg["fixed"]
        for s in full_cfg["starts"]:
            STARTS.append({k: s.get(k) for k in START_KEYS} | {"run": cond})
        SETTINGS.setdefault(cond, {k: v for k, v in c.items() if k != "args"} | {"args": {q: w for q, w in c["args"].items() if q != "shard"}})
        if SPLIT == "test":
            assert c["lams"] == [lam] and c["comp_sha256"] == comp_hash and c["rules_sha256"] == out["rules_sha256"], f"{name}: settings differ"
        else:
            assert lam in c["lams"] and c["comp_sha256"] == comp_hash, f"{name}: settings differ"
        assert c["args"]["split"] == SPLIT and not c["args"]["limit"]
        # audit item 5 after the runs: all fixed settings equal PARE's, except the one manipulated factor
        strip = lambda x: {k: (v if k != "args" else {q: w for q, w in v.items() if q not in ("cond", "probe", "shard")})
                           for k, v in x.items() if k != "prompt_extra"}
        FIXED_SEEN.setdefault(SPLIT, strip(c))
        assert strip(c) == FIXED_SEEN[SPLIT], f"{name}: a setting other than the manipulated factor differs from the other runs"
        nsh.add(c["args"]["nshards"])
        for l in open(f"{d}/records.jsonl"):
            r = json.loads(l); assert r["i"] not in rows, f"{name}: duplicate study"; rows[r["i"]] = r
    assert len(nsh) <= 1, f"{name}: mixed shard layouts"
    missing = [i for i in idx if i not in rows]
    assert not set(rows) - set(idx), f"{name}: studies outside the test set"
    if missing and not a.allow_partial: raise SystemExit(f"{name}: {len(missing)} studies missing")
    for i, r in rows.items(): assert r["study_id"] == man[i]["study_id"]
    return rows, len(missing)


class Lab:
    def __init__(self):
        from f1chexbert import F1CheXbert
        self.s = F1CheXbert(device="cuda:0"); self.c = {}
    def rrg_raw(self, t):                       # as 09_evaluate Labeler.rrg (text already prepared by the caller)
        t = t.strip() if t else ""
        if not t: return [0] * 14
        k = ("rrg", t)
        if k not in self.c:
            raw = self.s.get_label(t, mode="rrg"); self.c[k] = [int(raw[j]) if j < len(raw) and raw[j] != "" else 0 for j in range(14)]
        return self.c[k]
    def cls(self, t):
        t = t.strip() if t else ""
        if not t: return [""] * 14
        k = ("cls", t)
        if k not in self.c: self.c[k] = list(self.s.get_label(t, mode="classification"))
        return self.c[k]
    def eval(self, texts):                      # R1: clean().lower(), rrg
        return np.array([self.rrg_raw(clean(t).lower() if t else "") for t in texts], dtype=int)

L = Lab(); TEXTS = {}
for p, t in TEMPLATES.items():
    assert L.rrg_raw(clean(t).lower())[IDX[p]] == 1, f"template for {p} not CheXbert-positive"
ref = ref_labels(SPLIT, man)[idx]
preds, texts_n, info = {"baseline": L.eval(B)}, {}, {}
bl_cls = [L.cls(b) for b in B]; bl_rrg = [L.rrg_raw(b) for b in B]

for cond in CONDS:
    folder = cond if cond != "pare_alltoken" else "pare_alltoken"
    if not glob.glob(f"{W}/runs/{a.model}_{SPLIT}_{folder}/shard*/records.jsonl"):
        if SPLIT == "test": raise SystemExit(f"{cond}: no test run — final evaluation needs every condition")
        print(f"{cond}: no run yet"); continue
    rows, n_missing = load_run(folder)
    raw, merged, tmpl = [], [], []
    acts, n_steer, n_empty, n_err, n_noctl, secs = Counter(), 0, 0, 0, 0, []
    for k, i in enumerate(idx):
        r = rows.get(i)
        b = B[k]
        if r is None:                            # partial preview only
            raw.append(b); merged.append(b); tmpl.append(b); continue
        secs.append(r["sec"]); n_err += len(r.get("gen_errors", [])); n_noctl += bool(r.get("no_valid_control"))
        st = r["texts"].get(LK)
        targets = list(r["targets"]) if st is not None else []
        if st is not None:
            n_steer += 1; n_empty += not st.strip()
            m, ac = sm.safe_merge_negation_aware(b, st, targets, L.s, SPLITTER)
            for x in ac.values(): acts[x] += 1
            raw.append(st); merged.append(m)
        else:
            raw.append(b); merged.append(b)
        if cond == "pare":                       # probe + template: PARE's gate, 09_evaluate rules
            tg = list(r["targets"]) if st is not None else []
            neg = {p for p in tg if bl_cls[k][IDX[p]] == 0}
            add = [TEMPLATES[p] for p in tg if bl_rrg[k][IDX[p]] == 0 and p not in neg]
            t = b.rstrip()
            if add and t:
                if not t.endswith("."): t += "."
                t += " " + " ".join(add)
            tmpl.append(t if t else b)
    if SPLIT == "test" and n_err > MAX_ERR_RATE * len(idx):
        raise SystemExit(f"{cond}: {n_err} failed generations > {MAX_ERR_RATE:.1%} of studies (RULES R12)")
    key = "pare" if cond == "pare" else cond
    preds[f"{key}_raw"] = L.eval(raw); preds[f"{key}_merged"] = L.eval(merged)
    TEXTS[f"{key}_raw"], TEXTS[f"{key}_merged"] = raw, merged
    if cond == "pare": preds["probe_template"] = L.eval(tmpl); TEXTS["probe_template"] = tmpl
    info[cond] = dict(n_records=len(rows), n_missing=n_missing, n_steered=n_steer, steered_rate=n_steer / len(idx),
                      n_empty_steered=n_empty, n_generation_errors=n_err, n_no_valid_control=n_noctl,
                      merger_actions=dict(acts), sec_per_study=float(np.mean(secs)) if secs else None)
    print(f"{cond}: records {len(rows)}, steered {n_steer}, empty {n_empty}, errors {n_err}, no-valid-control {n_noctl}")


# ---------- metrics (as 09_evaluate.py, extended to micro-5 and macro-14) ----------
def counts(pred, r):
    return (((r == 1) & (pred == 1)).astype(np.int64), ((r == 0) & (pred == 1)).astype(np.int64),
            ((r == 1) & (pred == 0)).astype(np.int64))

def summ(TP, FP, FN):
    den = 2 * TP + FP + FN
    f1 = np.where(den > 0, 2 * TP / np.maximum(den, 1), 0.0)
    def micro(cols):
        t, fp, fn = TP[..., cols].sum(-1), FP[..., cols].sum(-1), FN[..., cols].sum(-1); d = 2 * t + fp + fn
        return np.where(d > 0, 2 * t / np.maximum(d, 1), 0.0)
    return f1, dict(macro_5=f1[..., S5].mean(-1), micro_5=micro(S5), macro_13=f1[..., A13].mean(-1),
                    macro_14=f1.mean(-1), micro_14=micro(list(range(14))))

def full(pred, r):
    tp, fp, fn = counts(pred, r); TP, FP, FN = tp.sum(0), fp.sum(0), fn.sum(0); TN = ((r == 0) & (pred == 0)).sum(0)
    f1, s = summ(TP, FP, FN)
    per = {l: dict(TP=int(TP[j]), FP=int(FP[j]), FN=int(FN[j]), TN=int(TN[j]),
                   sens=float(TP[j] / (TP[j] + FN[j])) if TP[j] + FN[j] else 0.0,
                   spec=float(TN[j] / (TN[j] + FP[j])) if TN[j] + FP[j] else 0.0, f1=float(f1[j])) for j, l in enumerate(L14)}
    return dict(per_label=per, **{k: float(v) for k, v in s.items()}, n=int(len(r)))

metrics = {k: full(v, ref) for k, v in preds.items()}
pairs = [(k, "baseline") for k in preds if k != "baseline"]
pairs += [(k, "pare_merged") for k in preds if k not in ("baseline", "pare_merged", "pare_raw") and "pare_merged" in preds]
pairs += [(k, "pare_raw") for k in preds if k.endswith("_raw") and k != "pare_raw" and "pare_raw" in preds]
if a.supp:                       # extra pairs only; the resampled study indices (and so all other CIs) are unchanged
    pairs += [(k, "pare_merged") for k in ("baseline", "pare_raw") if k in preds and "pare_merged" in preds]
cnt ={k: counts(v, ref) for k, v in preds.items()}
rng = np.random.default_rng(BOOT_SEED); n = len(ref)
MET = ["macro_5", "micro_5", "macro_13", "macro_14", "micro_14"]
diffs = {f"{x}-vs-{y}": {m: [] for m in MET} for x, y in pairs}
for _ in range(BOOT_N):
    ii = rng.integers(0, n, n)                   # one resample of studies, shared by all conditions (paired)
    res = {k: summ(tp[ii].sum(0), fp[ii].sum(0), fn[ii].sum(0))[1] for k, (tp, fp, fn) in cnt.items()}
    for x, y in pairs:
        for m in MET: diffs[f"{x}-vs-{y}"][m].append(float(res[x][m] - res[y][m]))
ci = {}
for k, d in diffs.items():
    x, y = k.split("-vs-")
    ci[k] = {m: dict(delta=metrics[x][m] - metrics[y][m], lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                     excludes_zero=bool(np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0)) for m, v in d.items()}
# provenance (audit items 5 and 11): one clean commit and identical runtime settings across every shard and condition
import subprocess
_g = lambda *c: subprocess.run(["git", "-C", f"{REPO}", *c], capture_output=True, text=True).stdout.strip()
commits = sorted({s["commit"] for s in STARTS}); runtime = {json.dumps({k: s[k] for k in START_KEYS if k not in ("commit", "dirty")},
                                                                 sort_keys=True) for s in STARTS}
if SPLIT == "test":
    assert len(commits) == 1 and not any(s["dirty"] for s in STARTS), f"test shards come from {len(commits)} commits or dirty code"
    assert len(runtime) == 1, "runtime settings (torch / cuDNN / TF32 / helper scripts) differ between shards"
out["provenance"] = dict(eval_commit=_g("rev-parse", "HEAD"), eval_dirty=bool(_g("status", "--porcelain", "midl", "scripts", "pare")),
                         run_commits=commits, n_shard_starts=len(STARTS), runtime_settings=sorted(runtime),
                         eval_env_lock=json.load(open(f"{W}/env_lock_chexagent_env.json"))["digest"],
                         eval_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
out["merger"] = MERGER; out["settings_by_condition"] = SETTINGS            # read from each run's config.json (item 5 table)
out.update(metrics=metrics, bootstrap=dict(n=BOOT_N, seed=BOOT_SEED, unit="study", paired=True, ci="percentile 95%", results=ci),
           conditions=info, gate_rate=info.get("pare", {}).get("steered_rate"),
           study_set_sha256=hashlib.sha256(json.dumps(sids).encode()).hexdigest()[:16])
os.makedirs(f"{RES}/eval", exist_ok=True)
if a.supp:
    # additions relative to the baseline report (labels that turn 0 -> 1), and whether the reference confirms them
    S5i = np.array(S5); add = {}
    for k in preds:
        if k == "baseline": continue
        new = (preds[k] == 1) & (preds["baseline"] == 0)
        d = {}
        for scope, cols in (("steer5", S5i), ("all14", np.arange(14))):
            nk = new[:, cols]; rk = ref[:, cols]
            d[scope] = dict(n_added=int(nk.sum()), n_confirmed=int((nk & (rk == 1)).sum()),
                            n_ref_negative_flipped=int((nk & (rk == 0)).sum()),
                            n_removed=int(((preds[k] == 0) & (preds["baseline"] == 1))[:, cols].sum()),
                            n_studies_with_addition=int(nk.any(1).sum()))
            d[scope]["precision_of_additions"] = d[scope]["n_confirmed"] / d[scope]["n_added"] if d[scope]["n_added"] else None
        d["per_pathology"] = {p: dict(n_added=int(new[:, IDX[p]].sum()), n_confirmed=int((new[:, IDX[p]] & (ref[:, IDX[p]] == 1)).sum()))
                              for p in STEER_5}
        add[k] = d
    out["additions_vs_baseline"] = add
    C = CACHE; os.makedirs(C, exist_ok=True)           # per-study data stays inside midl_work, never printed
    np.savez_compressed(f"{C}/{a.model}_{SPLIT}_labels.npz", ref=ref, **preds)
    json.dump(dict(study_index=idx, texts=TEXTS | {"baseline": B}), open(f"{C}/{a.model}_{SPLIT}_texts.json", "w"))
fn = f"{RES}/eval/{a.model}_{SPLIT}{'_PARTIAL' if a.allow_partial else ''}{'_DRYRUN' if a.dryrun_val else ''}{'_SUPP' if a.supp else ''}.json"
json.dump(out, open(fn, "w"), indent=1)
for k in preds: print(f"{k:22s} macro5 {metrics[k]['macro_5']:.4f} micro14 {metrics[k]['micro_14']:.4f}")
print("saved", fn)
