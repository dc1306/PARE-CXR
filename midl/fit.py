"""Refit probes, thresholds and Gaussian transport maps (RULES.md R1-R4). Prints aggregates only.

usage: fit.py --model {8b,3b} [--steer_layer_feats PATH] (default features: 8B new pass, 3B saved features)
Output: midl_work/refit/components_<model>.pkl and fit_<model>.json (aggregates)."""
import os, sys, json, time, glob, pickle, argparse, gc
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from scipy.linalg import sqrtm, inv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, E, STEER_5, IDX, load_manifest, findings_idx, ref_labels, Labeler, file_hash

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["8b", "3b"])
ap.add_argument("--pca", type=int, default=128); ap.add_argument("--tag", default="")
a = ap.parse_args()
OUT = f"{W}/refit"; os.makedirs(OUT, exist_ok=True)
MIN_STUDIES, MAX_TOK = 50, 100000
log = {"model": a.model, "pca": a.pca, "created": time.strftime("%Y-%m-%d %H:%M:%S")}

tr, va = load_manifest("train"), load_manifest("val")
tr_f, va_f = findings_idx(tr), findings_idx(va)
y_tr_all, y_va_all = ref_labels("train", tr), ref_labels("val", va)
log["n_train_with_findings"], log["n_val_with_findings"] = len(tr_f), len(va_f)
print(f"train with findings {len(tr_f)}/{len(tr)}, val with findings {len(va_f)}/{len(va)}", flush=True)


def load_chunks(split):
    files = sorted(glob.glob(f"{W}/refit/8b/{split}/shard*/chunk_*.npz"))
    parts = {}
    for f in files:
        z = np.load(f)
        for j, i in enumerate(z["i"]):
            parts[int(i)] = (f, j)
    return parts


# ---------- features + model-report labels ----------
if a.model == "8b":
    trp, vap = load_chunks("train"), load_chunks("val")
    assert set(tr_f) <= set(trp) and set(va_f) <= set(vap), "8B feature pass incomplete"
    cache = {}
    def get(parts, i, key):
        f, j = parts[i]
        if f not in cache: cache.clear(); cache[f] = np.load(f)
        return cache[f][key][j]
    X31_tr = np.stack([get(trp, i, "l31v") for i in tr_f]).astype(np.float32)
    X31_va = np.stack([get(vap, i, "l31v") for i in va_f]).astype(np.float32)
    A31_tr = np.stack([get(trp, i, "l31a") for i in tr_f]).astype(np.float32)
    A31_va = np.stack([get(vap, i, "l31a") for i in va_f]).astype(np.float32)
    L3 = {}                                      # load each chunk once (sequential), keep fp16 in RAM (~11 GB)
    for f in sorted({trp[i][0] for i in tr_f}):
        z = np.load(f); arr = z["l3"]
        for j, i in enumerate(z["i"]):
            L3[int(i)] = arr[j]
    steer_get = lambda i: L3[i].astype(np.float32)
    rec = {}
    for f in glob.glob(f"{W}/refit/8b/train/shard*/records.jsonl"):
        for line in open(f):
            r = json.loads(line); rec[r["i"]] = r["candidate_findings"]
    reports = [rec[i] for i in tr_f]
    HID, NV = 4096, 128
else:
    meta = pickle.load(open(f"{E}/pare_13_3b/features_3b_meta.pkl", "rb"))
    assert meta["train_sids"] == [s["study_id"] for s in tr] and meta["val_sids"] == [s["study_id"] for s in va]
    steer = np.load(f"{E}/pare_13_3b/train_steer.npy", mmap_mode="r")
    X31_tr = np.load(f"{E}/pare_13_3b/train_probe.npy")[tr_f].astype(np.float32)
    X31_va = np.load(f"{E}/pare_13_3b/val_probe.npy")[va_f].astype(np.float32)
    steer_get = lambda i: np.asarray(steer[i], dtype=np.float32)
    saved = json.load(open(f"{E}/pare_13_3b/train_baseline_reports.json"))["results"]
    assert [r["study_id"] for r in saved] == [s["study_id"] for s in tr]
    reports = [saved[i]["candidate_findings"] for i in tr_f]
    HID, NV = 2560, int(meta["n_vis_per_study"])

import hashlib
rep_hash = hashlib.sha256(json.dumps(reports).encode()).hexdigest()[:16]   # cache is tied to the exact reports
lab_path = f"{OUT}/model_labels_train_{a.model}_{rep_hash}.npy"
log["model_reports_sha256_16"] = rep_hash
if os.path.exists(lab_path):
    y_model = np.load(lab_path)
else:
    y_model = Labeler().many(reports); np.save(lab_path, y_model)      # rows = tr_f order
assert y_model.shape == (len(tr_f), 14), f"model label cache has shape {y_model.shape}"
Y_tr = y_tr_all[tr_f]; Y_va = y_va_all[va_f]


# ---------- probes ----------
def fit_probes(Xtr, Xva):
    sc = StandardScaler().fit(Xtr); dtr, dva = sc.transform(Xtr), sc.transform(Xva)
    pr, th, au = {}, {}, {}
    for p in STEER_5:
        j = IDX[p]
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.01, class_weight="balanced",
                                 max_iter=5000, random_state=42).fit(dtr, Y_tr[:, j])
        s = clf.predict_proba(dva)[:, 1]
        fpr, tpr, t = roc_curve(Y_va[:, j], s); b = int(np.argmax(tpr - fpr))
        assert np.isfinite(t[b]), f"{p}: Youden threshold is not finite"
        pr[p], th[p], au[p] = clf, float(t[b]), float(roc_auc_score(Y_va[:, j], s))
    return sc, pr, th, au

sc31, probes, thr, auc = fit_probes(X31_tr, X31_va)
log["probe_val_auroc"], log["thresholds"] = auc, thr
log["train_pos_rate"] = {p: float(Y_tr[:, IDX[p]].mean()) for p in STEER_5}
log["val_pos_rate"] = {p: float(Y_va[:, IDX[p]].mean()) for p in STEER_5}
print("probe val AUROC (visual tokens):", {p: round(v, 4) for p, v in auc.items()}, flush=True)
abl = None
if a.model == "8b":
    abl = fit_probes(A31_tr, A31_va)
    log["probe_val_auroc_alltoken_ablation"] = abl[3]
    print("probe val AUROC (all tokens, ablation):", {p: round(v, 4) for p, v in abl[3].items()}, flush=True)


# ---------- maps ----------
def compute_monge(Xs, Xt):
    mu_s, mu_t, d = Xs.mean(0), Xt.mean(0), Xs.shape[1]
    Ss = LedoitWolf().fit(Xs).covariance_ if Xs.shape[0] > d else np.cov(Xs.T) + 1e-3 * np.eye(d)
    St = LedoitWolf().fit(Xt).covariance_ if Xt.shape[0] > d else np.cov(Xt.T) + 1e-3 * np.eye(d)
    Sh = np.real(sqrtm(Ss)); Shi = np.real(inv(Sh))
    A = Shi @ np.real(sqrtm(Sh @ St @ Sh)) @ Shi
    return mu_s.astype(np.float32), mu_t.astype(np.float32), ((A + A.T) / 2).astype(np.float32)

maps, counts = {}, {}
for p in STEER_5:
    j = IDX[p]
    tp = np.where((Y_tr[:, j] == 1) & (y_model[:, j] == 1))[0]; fn = np.where((Y_tr[:, j] == 1) & (y_model[:, j] == 0))[0]
    counts[p] = dict(TP=int(len(tp)), FN=int(len(fn)))
    assert len(tp) >= MIN_STUDIES and len(fn) >= MIN_STUDIES, f"{p}: too few TP/FN {counts[p]}"
    rng = np.random.RandomState(42)
    if a.model == "3b" and (len(tp) + len(fn)) * NV > MAX_TOK:        # same memory-bounded rule as the original 3B fit
        r = MAX_TOK / ((len(tp) + len(fn)) * NV)
        tp_s = tp[rng.choice(len(tp), min(max(MIN_STUDIES, int(len(tp) * r)), len(tp)), replace=False)]
        fn_s = fn[rng.choice(len(fn), min(max(MIN_STUDIES, int(len(fn) * r)), len(fn)), replace=False)]
    else:
        tp_s, fn_s = tp, fn
    counts[p].update(TP_used=int(len(tp_s)), FN_used=int(len(fn_s)))
    tp_tok = np.concatenate([steer_get(tr_f[k]) for k in tp_s]).reshape(-1, HID)
    fn_tok = np.concatenate([steer_get(tr_f[k]) for k in fn_s]).reshape(-1, HID)
    sc = StandardScaler().fit(np.vstack([tp_tok, fn_tok]))
    tps, fns = sc.transform(tp_tok), sc.transform(fn_tok); del tp_tok, fn_tok; gc.collect()
    n_fit = min(MAX_TOK, len(tps) + len(fns)); n_tp = int(n_fit * len(tps) / (len(tps) + len(fns)))
    sub = np.vstack([tps[rng.choice(len(tps), min(n_tp, len(tps)), replace=False)],
                     fns[rng.choice(len(fns), min(n_fit - n_tp, len(fns)), replace=False)]])
    pca = PCA(n_components=a.pca, random_state=42).fit(sub); del sub
    mu_s, mu_t, A = compute_monge(pca.transform(fns), pca.transform(tps)); del tps, fns; gc.collect()
    maps[p] = dict(A=A, mu_s=mu_s, mu_t=mu_t, sc_mean=sc.mean_.astype(np.float32), sc_scale=sc.scale_.astype(np.float32),
                   pca_mean=pca.mean_.astype(np.float32), pca_comp=pca.components_.astype(np.float32))
    counts[p]["pca_var"] = float(pca.explained_variance_ratio_.sum())
    print(f"map {p}: {counts[p]}", flush=True)
log["tp_fn"] = counts

comp = dict(model=a.model, probes=probes, thresholds=thr, sc_probe=sc31, monge_maps=maps, n_vis=NV, hidden=HID,
            steer_layer=3, probe_layer=31, probe_tokens="visual", pca_dims=a.pca, rules="results_midl/RULES.md R1-R4",
            alltoken_ablation=(dict(sc_probe=abl[0], probes=abl[1], thresholds=abl[2]) if abl else None))
path = f"{OUT}/components_{a.model}{a.tag}.pkl"
pickle.dump(comp, open(path, "wb"))
log["components_file"], log["components_sha256_16"] = path, file_hash(path)
import subprocess
_g = lambda *c: subprocess.run(["git", "-C", f"{W}/PARE-CXR", *c], capture_output=True, text=True).stdout.strip()
log["commit"], log["dirty"] = _g("rev-parse", "HEAD"), bool(_g("status", "--porcelain", "midl", "scripts", "pare"))
log["rules_sha256"] = hashlib.sha256(open("/mnt/raid/obed/Medical_MoE_Project/results_midl/RULES.md", "rb").read()).hexdigest()
log["env_lock"] = json.load(open(f"{W}/env_lock_{'chexagent_env' if a.model == '8b' else 'chexagent3b'}.json"))["digest"]
json.dump(log, open(f"{OUT}/fit_{a.model}{a.tag}.json", "w"), indent=1)
print("saved", path, log["components_sha256_16"])
