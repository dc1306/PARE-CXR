"""Audit item 8 on 20 training studies' layer-3 visual features (CPU). Prints checks + PASS/FAIL only.
usage: sanity_displacements.py --model {8b,3b}; exit code 1 on failure."""
import os, sys, json, glob, pickle, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, E, STEER_5, other_maps, condition_delta, displacement, load_manifest, findings_idx

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
comp = pickle.load(open(f"{W}/refit/components_{a.model}.pkl", "rb"))
tr = load_manifest("train"); fi = findings_idx(tr)[:20]
if a.model == "8b":
    toks = []
    for f in sorted(glob.glob(f"{W}/refit/8b/train/shard*/chunk_*.npz")):
        z = np.load(f)
        for j, i in enumerate(z["i"]):
            if int(i) in fi: toks.append(z["l3"][j].astype(np.float32))
        if len(toks) >= 20: break
else:
    st = np.load(f"{E}/pare_13_3b/train_steer.npy", mmap_mode="r"); toks = [np.asarray(st[i], np.float32) for i in fi]
assert len(toks) >= 20, f"only {len(toks)} studies found"
ok = True; worst = {"mean_token_spread": 0.0, "mean_vs_formula": 0.0, "random_norm_rel": 0.0, "othermap_vs_formula": 0.0}
for k, x in enumerate(toks[:20]):
    x = torch.tensor(x); assert x.shape[0] == comp["n_vis"]
    fired = STEER_5[: 1 + k % 5]
    dm, _ = condition_delta("mean", x, fired, comp, 1.0, k)
    assert all(torch.equal(dm[0], dm[t]) for t in range(dm.shape[0])), "mean shift not identical across tokens"
    worst["mean_token_spread"] = max(worst["mean_token_spread"], float((dm - dm[0:1]).abs().max()))
    do, _ = condition_delta("othermap", x, fired, comp, 0.7, k)
    om = other_maps(fired)
    assert not set(om) & set(fired) and len(om) == (len(fired) if len(fired) < 5 else 0)   # never a fired map
    if om:
        dof = 0.7 * displacement(x, [comp["monge_maps"][q] for q in om], "pare")
        worst["othermap_vs_formula"] = max(worst["othermap_vs_formula"], float((do - dof).abs().max()))
    else:
        assert do is None                                            # all 5 fired: no valid control
    for fs in ([STEER_5[0], STEER_5[1]], [STEER_5[4], STEER_5[0]], STEER_5[:4]):   # hand-checked cases
        print("other maps", [p[:4] for p in fs], "->", [q[:4] for q in other_maps(fs)])
    ref = torch.zeros_like(dm[0])
    for p in fired:
        mm = comp["monge_maps"][p]
        ref += torch.tensor((mm["mu_t"] - mm["mu_s"]) @ mm["pca_comp"] * (mm["sc_scale"] + 1e-8))
    worst["mean_vs_formula"] = max(worst["mean_vs_formula"], float((dm[0] - ref).abs().max() / ref.abs().max()))
    dp, _ = condition_delta("pare", x, fired, comp, 0.5, k); dr, _ = condition_delta("random", x, fired, comp, 0.5, k)
    rel = ((dr.norm(dim=1) - dp.norm(dim=1)).abs() / dp.norm(dim=1).clamp_min(1e-12)).max()
    worst["random_norm_rel"] = max(worst["random_norm_rel"], float(rel))
    d0, _ = condition_delta("pare", x, fired, comp, 0.0, k); assert float(d0.abs().max()) == 0.0
    dr2, _ = condition_delta("random", x, fired, comp, 0.5, k); assert torch.equal(dr, dr2)     # seeded, reproducible
    _, tg = condition_delta("othermap", x, fired, comp, 1.0, k); assert tg == fired             # merger uses fired
print("worst:", worst)
ok &= (worst["mean_token_spread"] == 0.0 and worst["mean_vs_formula"] < 1e-4 and worst["random_norm_rel"] < 1e-5
       and worst["othermap_vs_formula"] == 0.0)
exp = {("Atelectasis", "Cardiomegaly"): ["Consolidation", "Consolidation"],
       ("Pleural Effusion", "Atelectasis"): ["Cardiomegaly", "Cardiomegaly"],
       tuple(STEER_5[:4]): ["Pleural Effusion"] * 4, tuple(STEER_5): [], ("Edema",): ["Pleural Effusion"]}
tab_ok = all(other_maps(list(k)) == v for k, v in exp.items())
print("other-map rule (A3) hand-checked cases:", "PASS" if tab_ok else "FAIL")
ok &= tab_ok
print("lambda=0 gives zero displacement: True")
print("SANITY_DISPLACEMENTS", a.model, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
