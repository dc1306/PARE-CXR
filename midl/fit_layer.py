"""RULES_extras X1: refit ONLY the transport maps at another steering layer (validation-only sensitivity analysis).
Probes, thresholds and gate are copied unchanged from the main components; the map fitting below is a verbatim copy
of fit.py (same studies, TP/FN, scaler, PCA 128, Ledoit-Wolf, seeds, 3B token cap). Training features at the new
layer are extracted on the fly (model forward on the training studies the fit uses; same prompt and visual positions
as the main pipeline). Prints aggregates only. usage: fit_layer.py --model {8b,3b} --layer L"""
import os, sys, json, glob, pickle, argparse, gc, time
import numpy as np, torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from scipy.linalg import sqrtm, inv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, D3B, STEER_5, IDX, load_manifest, findings_idx, ref_labels, file_hash

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["8b", "3b"])
ap.add_argument("--layer", type=int, required=True); a = ap.parse_args()
assert a.layer != 3
MIN_STUDIES, MAX_TOK, PCA_D = 50, 100000, 128
main = pickle.load(open(f"{W}/refit/components_{a.model}.pkl", "rb"))
tr = load_manifest("train"); tr_f = findings_idx(tr); Y_tr = ref_labels("train", tr)[tr_f]
fitlog = json.load(open(f"{W}/refit/fit_{a.model}.json"))
lab = f"{W}/refit/model_labels_train_{a.model}_{fitlog['model_reports_sha256_16']}.npy" if "model_reports_sha256_16" in fitlog \
    else f"{W}/refit/model_labels_train_{a.model}.npy"                       # 3B main fit predates the hashed name
y_model = np.load(lab); assert y_model.shape == (len(tr_f), 14)
NV, HID = main["n_vis"], main["hidden"]

# ---------- model + feature extraction at layer L (same prompt / positions as steer.py) ----------
if a.model == "8b":
    from transformers import AutoModelForCausalLM, AutoProcessor
    model = AutoModelForCausalLM.from_pretrained("StanfordAIMI/CheXagent-8b", torch_dtype=torch.float16, trust_remote_code=True).to("cuda:0").eval()
    proc = AutoProcessor.from_pretrained("StanfordAIMI/CheXagent-8b", trust_remote_code=True)
    dec = model.language_model.model.layers
    def run(s):
        imgs = [Image.open(p).convert("RGB") for p in s["image_paths"]]
        ind = s["section_indication"] or "None provided"
        inp = proc(images=imgs, text=f' USER: <s>Given the indication: "{ind}", write a structured findings section for the CXR. ASSISTANT: <s>', return_tensors="pt")
        for k, v in inp.items():
            if isinstance(v, torch.Tensor):
                inp[k] = v.to("cuda:0") if v.dtype in (torch.long, torch.int) else v.to("cuda:0", dtype=torch.float16)
        cap.clear(); pos.clear(); pos.append(torch.arange(NV)); explen.append(NV + inp["input_ids"].shape[1])
        model(**inp)
        return cap["x"].half().numpy()                                    # stored fp16 like the main 8B features
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("StanfordAIMI/CheXagent-2-3b", trust_remote_code=True).to(torch.bfloat16).to("cuda:0").eval()
    tok = AutoTokenizer.from_pretrained("StanfordAIMI/CheXagent-2-3b", trust_remote_code=True)
    dec = model.model.layers
    os.makedirs("/tmp/pare_midl/", exist_ok=True)
    TMP = f"/tmp/pare_midl/p{os.getpid() % 10**8:08d}.png"; assert len(TMP) == 28
    def run(s):
        Image.open(s["image_paths"][0]).convert("RGB").save(TMP)
        ind = s.get("section_indication") or "None provided"
        q = tok.from_list_format([{"image": TMP}, {"text": f'Given the indication: "{ind}", write a structured findings section for the CXR.'}])
        ids = tok.apply_chat_template([{"from": "system", "value": "You are a helpful assistant."}, {"from": "human", "value": q}],
                                      add_generation_prompt=True, return_tensors="pt").to("cuda:0")
        p = torch.where(ids[0] == 50297)[0].cpu(); assert len(p) == NV == 996
        cap.clear(); pos.clear(); pos.append(p); explen.append(ids.shape[1])
        model(ids); os.remove(TMP)
        return cap["x"].numpy()                                           # float32 like the saved 3B features
cap, pos, explen = {}, [], []
def hook(m, i, o):
    h = o[0] if isinstance(o, tuple) else o
    if h.shape[1] > 1 and "x" not in cap:
        assert h.shape[1] == explen[-1]
        cap["x"] = h[0, pos[0].to(h.device), :].detach().float().cpu()
    return o
dec[a.layer].register_forward_hook(hook)
FEATS = {}
def steer_get(i):
    if i not in FEATS:
        with torch.no_grad(): FEATS[i] = run(tr[i])
    return FEATS[i].astype(np.float32)

# ---------- map fitting: verbatim copy of fit.py ----------
def compute_monge(Xs, Xt):
    mu_s, mu_t, d = Xs.mean(0), Xt.mean(0), Xs.shape[1]
    Ss = LedoitWolf().fit(Xs).covariance_ if Xs.shape[0] > d else np.cov(Xs.T) + 1e-3 * np.eye(d)
    St = LedoitWolf().fit(Xt).covariance_ if Xt.shape[0] > d else np.cov(Xt.T) + 1e-3 * np.eye(d)
    Sh = np.real(sqrtm(Ss)); Shi = np.real(inv(Sh))
    A = Shi @ np.real(sqrtm(Sh @ St @ Sh)) @ Shi
    return mu_s.astype(np.float32), mu_t.astype(np.float32), ((A + A.T) / 2).astype(np.float32)

t0 = time.time(); maps, counts = {}, {}
for p in STEER_5:
    j = IDX[p]
    tp = np.where((Y_tr[:, j] == 1) & (y_model[:, j] == 1))[0]; fn = np.where((Y_tr[:, j] == 1) & (y_model[:, j] == 0))[0]
    counts[p] = dict(TP=int(len(tp)), FN=int(len(fn)))
    rng = np.random.RandomState(42)
    if a.model == "3b" and (len(tp) + len(fn)) * NV > MAX_TOK:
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
    pca = PCA(n_components=PCA_D, random_state=42).fit(sub); del sub
    mu_s, mu_t, A = compute_monge(pca.transform(fns), pca.transform(tps)); del tps, fns; gc.collect()
    maps[p] = dict(A=A, mu_s=mu_s, mu_t=mu_t, sc_mean=sc.mean_.astype(np.float32), sc_scale=sc.scale_.astype(np.float32),
                   pca_mean=pca.mean_.astype(np.float32), pca_comp=pca.components_.astype(np.float32))
    counts[p]["pca_var"] = float(pca.explained_variance_ratio_.sum())
    print(f"layer {a.layer} map {p}: {counts[p]} ({len(FEATS)} studies extracted, {time.time() - t0:.0f} s)", flush=True)

comp = dict(main, monge_maps=maps, steer_layer=a.layer, rules="results_midl/RULES_extras.md X1")
path = f"{W}/refit/components_{a.model}_L{a.layer}.pkl"
pickle.dump(comp, open(path, "wb"))
json.dump(dict(model=a.model, layer=a.layer, tp_fn=counts, n_studies_extracted=len(FEATS), components_sha256_16=file_hash(path),
               probes_from=f"components_{a.model}.pkl", created=time.strftime("%Y-%m-%d %H:%M:%S")),
          open(f"{W}/refit/fit_{a.model}_L{a.layer}.json", "w"), indent=1)
print("saved", path)
