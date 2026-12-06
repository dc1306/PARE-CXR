"""Audit item 5, checked by code: every condition differs from PARE only in its one manipulated factor.
(a) The exact steer.py command line of every test job (rebuilt by queue_test.build_jobs) is compared field by field.
(b) The displacement and merger targets of every condition are recomputed from the components on 20 training studies
    and compared with PARE's definition. (c) A settings table is written to results_midl/audit_conditions.md.
CPU only, no test data. usage: audit_conditions.py --model {8b,3b}; exit 1 on failure."""
import os, sys, json, glob, pickle, argparse, itertools
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/mnt/raid/obed/Medical_MoE_Project/midl_work/scripts_midl")
from common import W, E, PROJ, STEER_5, condition_delta, displacement, random_like, other_maps, load_manifest, findings_idx
import queue_test

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
comp = pickle.load(open(f"{W}/refit/components_{a.model}.pkl", "rb")); mm = comp["monge_maps"]
ok, rows = True, []

# (a) command lines
jobs = [j for j in queue_test.build_jobs() if j[1] == a.model]
def parse(args):
    d = {args[k][2:]: args[k + 1] for k in range(0, len(args), 2)}; return d
by = {}
for name, model, script, args in jobs:
    d = parse(args); assert os.path.basename(script) == "steer.py"
    by.setdefault((d["cond"], d.get("probe", "visual")), []).append(d)
ref = by[("pare", "visual")]
for (cond, probe), lst in sorted(by.items()):
    assert len(lst) == queue_test.NSH and sorted(int(d["shard"]) for d in lst) == list(range(queue_test.NSH))
    diff = set()
    for d, r in zip(sorted(lst, key=lambda x: x["shard"]), sorted(ref, key=lambda x: x["shard"])):
        diff |= {k for k in set(d) | set(r) if d.get(k) != r.get(k)}
    allowed = {"pare": set(), "mean": {"cond"}, "random": {"cond"}, "nogate": {"cond"}, "othermap": {"cond"},
               "prompt": {"cond"}}[cond] if probe == "visual" else {"probe"}
    good = diff == allowed and "lams" not in lst[0] and "comp" not in lst[0] and "limit" not in lst[0]
    ok &= good
    print(f"command line {cond}/{probe}: differs from PARE in {sorted(diff) or 'nothing'} -> {'PASS' if good else 'FAIL'}")

# (b) displacements and merger targets on 20 training studies
tr = load_manifest("train"); fi = findings_idx(tr)[:20]
if a.model == "8b":
    toks = []
    for f in sorted(glob.glob(f"{W}/refit/8b/train/shard*/chunk_*.npz")):
        z = np.load(f)
        toks += [z["l3"][j].astype(np.float32) for j, i in enumerate(z["i"]) if int(i) in fi]
        if len(toks) >= 20: break
else:
    st = np.load(f"{E}/pare_13_3b/train_steer.npy", mmap_mode="r"); toks = [np.asarray(st[i], np.float32) for i in fi]
fired_sets = [list(c) for r in range(0, 6) for c in itertools.combinations(STEER_5, r)]   # all 32 gate outcomes
lam, bad = 0.37, 0
for k, x in enumerate(toks[:20]):
    x = torch.tensor(x)
    for fired in fired_sets[k % 4::4]:
        dp, tp = condition_delta("pare", x, fired, comp, lam, k)
        if not fired:
            for c in ("pare", "mean", "random", "othermap"):
                bad += condition_delta(c, x, fired, comp, lam, k) != (None, [])
            dn, tn = condition_delta("nogate", x, fired, comp, lam, k)
            bad += tn != STEER_5 or not torch.allclose(dn, lam * displacement(x, [mm[p] for p in STEER_5], "pare"))
            continue
        bad += tp != fired or not torch.equal(dp, lam * displacement(x, [mm[p] for p in fired], "pare"))
        dm, tm = condition_delta("mean", x, fired, comp, lam, k)
        bad += tm != fired or not torch.equal(dm, lam * displacement(x, [mm[p] for p in fired], "mean"))
        dr, trr = condition_delta("random", x, fired, comp, lam, k)
        bad += trr != fired or not torch.allclose(dr, lam * random_like(dp / lam, k), rtol=1e-5, atol=1e-6)
        bad += float(((dr.norm(dim=1) - dp.norm(dim=1)).abs() / dp.norm(dim=1).clamp_min(1e-12)).max()) > 1e-5
        do, to = condition_delta("othermap", x, fired, comp, lam, k)
        om = other_maps(fired)
        bad += bool(to != fired or (do is None) != (not om)
                    or (bool(om) and not torch.equal(do, lam * displacement(x, [mm[q] for q in om], "pare"))))
        dn, tn = condition_delta("nogate", x, fired, comp, lam, k)
        bad += tn != STEER_5 or not torch.equal(dn, lam * displacement(x, [mm[p] for p in STEER_5], "pare"))
print(f"displacement/merger-target checks on 20 studies x all gate outcomes: {bad} problems")
ok &= bad == 0

# (c) settings table (from code constants, written for the paper's appendix)
SET = ["cohort", "prompt", "decoding", "gate (probe+threshold)", "maps applied", "λ", "merger targets", "seed"]
T = {"pare": ["2,255 test w/ findings", "R10 base", "greedy, 512", "fired", "own Gaussian maps", "selected", "fired", "—"],
     "mean": None, "random": None, "nogate": None, "othermap": None, "prompt": None}
P = T["pare"]
T["mean"] = P[:4] + ["own maps, A = I (mean shift)"] + P[5:]
T["random"] = P[:4] + ["random direction, PARE norm per token"] + P[5:7] + ["[2027, study index]"]
T["nogate"] = P[:3] + ["all 5 (no gate)", "all 5 own maps", "selected", "all 5", "—"]
T["othermap"] = P[:4] + ["next NON-fired pathology's map (A3)"] + P[5:]
T["prompt"] = P[:1] + ["R10 base + 1 sentence"] + P[2:4] + ["none (no steering)", "— (no λ)", "fired", "—"]
md = ["# Condition settings (generated by audit_conditions.py; checked by code above)", "",
      f"Command-line and displacement checks for {a.model}: {'PASS' if ok else 'FAIL'}", "",
      "| condition | " + " | ".join(SET) + " | differs from PARE in |", "|---" * (len(SET) + 2) + "|"]
for c, v in T.items():
    d = [SET[j] for j in range(len(SET)) if v[j] != P[j]]
    md.append(f"| {c} | " + " | ".join(v) + f" | {', '.join(d) or '—'} |")
open(f"{PROJ}/results_midl/audit_conditions_{a.model}.md", "w").write("\n".join(md) + "\n")
print("AUDIT_CONDITIONS", a.model, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
