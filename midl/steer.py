"""Steered / control generation for one model, split and condition (RULES.md R5, R8, R9). Sharded + resumable.
Prints progress counts and timing only.

usage: steer.py --model {8b,3b} --split {val,test} --cond {pare,mean,random,nogate,othermap,prompt}
                [--lams 0.05,0.1,...] [--comp PATH] [--probe {visual,alltoken}] --shard K --nshards N [--limit 20] [--tag T]
val  -> the fixed 400-study selection subset (R5); also generates the unsteered baseline of each study.
test -> all test studies with findings; unsteered studies keep the baseline report (8B: new pass; 3B: saved, 0d-identical).
"""
import os, sys, json, time, argparse, pickle
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, E, STEER_5, other_maps, load_manifest, findings_idx, val_subset, condition_delta, Shard
state = {"pos": None, "capture": False, "cap": {}, "delta": None, "applied": False, "expect_len": None}

ap = argparse.ArgumentParser()
for k, d in [("--model", None), ("--split", None), ("--cond", "pare"), ("--lams", None), ("--comp", None),
             ("--probe", "visual"), ("--tag", "")]:
    ap.add_argument(k, default=d)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--steer_layer", type=int, default=3)    # RULES_extras X1 (validation only); main = 3
ap.add_argument("--crash_after", type=int, default=0)      # audit item 9 test only: simulate a kill mid-write
ap.add_argument("--save_feats", type=int, default=0)       # audit: save captured features (train check only)
a = ap.parse_args()
PROMPT_EXTRA = "Pay particular attention to whether the following are present: {}."   # RULES R10 (approved 2026-12-05)
comp = pickle.load(open(a.comp or f"{W}/refit/components_{a.model}.pkl", "rb"))
if a.lams == "none":                                       # unsteered only (baseline-equivalence check)
    lams = []
elif a.lams:
    lams = [float(x) for x in a.lams.split(",")]
else:
    sel = json.load(open(f"{W}/selection/selected_lambda.json"))
    lams = [float(sel[a.model])]
if a.probe == "alltoken":
    pr = comp["alltoken_ablation"]; probes, thr, scp = pr["probes"], pr["thresholds"], pr["sc_probe"]
else:
    probes, thr, scp = comp["probes"], comp["thresholds"], comp["sc_probe"]

assert a.split in ("train", "val", "test")
if a.split == "train": assert a.lams == "none" and a.limit and a.limit <= 50, "train split: baseline check only"
man = load_manifest(a.split)
idx = val_subset(load_manifest("val")) if a.split == "val" else findings_idx(man)
if a.split == "test" and not a.limit and len(idx) != 2255: sys.exit(f"test set has {len(idx)} studies, expected 2255 (R6)")
if a.limit: idx = idx[:a.limit]
mine = idx[a.shard::a.nshards]
name = f"{a.model}_{a.split}_{a.cond}{'_' + a.probe if a.probe != 'visual' else ''}{a.tag}"
od = f"{W}/runs/{name}/shard{a.shard:02d}of{a.nshards:02d}"
import hashlib, subprocess, glob
RULES = "/mnt/raid/obed/Medical_MoE_Project/results_midl/RULES.md"
rules_hash = hashlib.sha256(open(RULES, "rb").read()).hexdigest()
if a.split == "test":                                    # QUALITY GATE: test runs only after the audit (not an assert)
    if not os.path.exists(f"{W}/AUDIT_PASSED"):
        sys.exit("Test-set runs are blocked until midl_work/AUDIT_PASSED exists")
    if not os.path.exists(f"{W}/RULES.sha256") or rules_hash != open(f"{W}/RULES.sha256").read().split()[0]:
        sys.exit("RULES.md is not frozen or changed since it was frozen")
sh = Shard(f"{od}/records.jsonl")
todo = [i for i in mine if i not in sh.done]
_git = lambda *c: subprocess.run(["git", "-C", f"{W}/PARE-CXR", *c], capture_output=True, text=True).stdout.strip()
compf = a.comp or f"{W}/refit/components_{a.model}.pkl"
FIXED = dict(args={k: v for k, v in vars(a).items() if k not in ("crash_after",)}, lams=lams, comp_file=compf,
             comp_sha256=hashlib.sha256(open(compf, "rb").read()).hexdigest()[:16], rules_sha256=rules_hash,
             env_lock=json.load(open(f"{W}/env_lock_{'chexagent_env' if a.model == '8b' else 'chexagent3b'}.json"))["digest"],
             steer_layer=a.steer_layer, probe_layer=31, n_vis=comp["n_vis"], prompt_extra=PROMPT_EXTRA if a.cond == "prompt" else None)
cfgp = f"{od}/config.json"
if os.path.exists(cfgp):                                 # a resume must use exactly the same settings
    old = json.load(open(cfgp))
    for k, v in FIXED.items():
        if k == "rules_sha256" and a.split != "test": continue
        if json.loads(json.dumps(v)) != old["fixed"][k]:
            sys.exit(f"resume refused: setting '{k}' differs from the earlier start of this shard")
    starts = old["starts"]
else:
    starts = []
_dirty = bool(_git("status", "--porcelain", "midl", "scripts", "pare"))
if a.split == "test" and _dirty:
    sys.exit("test runs refuse uncommitted code: commit midl/, scripts/, pare/ first")
_helpers = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
            for f in sorted(glob.glob(f"{W}/scripts_midl/*.py")) + [f"{W}/scripts_midl/launch.sh"]}
starts.append(dict(commit=_git("rev-parse", "HEAD"), dirty=_dirty, helpers_sha256=_helpers,
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                   torch=torch.__version__, cudnn_deterministic=torch.backends.cudnn.deterministic,
                   cudnn_benchmark=torch.backends.cudnn.benchmark, tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                   done_before=len(mine) - len(todo)))
json.dump(dict(fixed=FIXED, starts=starts), open(cfgp, "w"), indent=1)
print(f"[{name} {a.shard}/{a.nshards}] lams={lams} assigned {len(mine)}, todo {len(todo)}", flush=True)
if not todo: sys.exit(0)

# ---------------- model wrappers ----------------
if a.model == "8b":
    from transformers import AutoModelForCausalLM, AutoProcessor
    CK = "StanfordAIMI/CheXagent-8b"
    model = AutoModelForCausalLM.from_pretrained(CK, torch_dtype=torch.float16, trust_remote_code=True).to("cuda:0").eval()
    proc = AutoProcessor.from_pretrained(CK, trust_remote_code=True); tok = proc.tokenizer
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    dec = model.language_model.model.layers

    def prepare(s, extra=""):
        imgs = [Image.open(p).convert("RGB") for p in s["image_paths"]]
        ind = s["section_indication"] or "None provided"
        q = f'Given the indication: "{ind}", write a structured findings section for the CXR.' + (" " + extra if extra else "")
        inp = proc(images=imgs, text=f" USER: <s>{q} ASSISTANT: <s>", return_tensors="pt")
        for k, v in inp.items():
            if isinstance(v, torch.Tensor):
                inp[k] = v.to("cuda:0") if v.dtype in (torch.long, torch.int) else v.to("cuda:0", dtype=torch.float16)
        pos = torch.arange(comp["n_vis"])                                  # R9: positions 0-127
        state["expect_len"] = comp["n_vis"] + inp["input_ids"].shape[1]   # 128 query tokens precede the text
        return inp, pos, None

    def generate(inp):
        o = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=512, temperature=1.0, top_p=1.0,
                           use_cache=True, pad_token_id=tok.pad_token_id)
        return tok.decode(o[0], skip_special_tokens=True).strip()
    forward = lambda inp: model(**inp)
else:
    import ast, types                      # read GEN_CONFIG from the public 3B baseline script without executing it
    _tree = ast.parse(open(f"{W}/PARE-CXR/scripts/04_baseline_3b.py").read())
    _node = next(n for n in _tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GEN_CONFIG")
    s04 = types.SimpleNamespace(GEN_CONFIG={k.arg: ast.literal_eval(k.value) for k in _node.value.keywords})
    assert s04.GEN_CONFIG == dict(do_sample=False, num_beams=1, max_new_tokens=512, temperature=1.0, top_p=1.0, use_cache=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    CK = "StanfordAIMI/CheXagent-2-3b"
    model = AutoModelForCausalLM.from_pretrained(CK, trust_remote_code=True).to(torch.bfloat16).to("cuda:0").eval()
    tok = AutoTokenizer.from_pretrained(CK, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    dec = model.model.layers
    TMPDIR = "/tmp/pare_midl/"; os.makedirs(TMPDIR, exist_ok=True)
    TMP = f"{TMPDIR}p{os.getpid() % 10**8:08d}.png"; assert len(TMP) == 28            # R9: fixed 28 characters
    IMG = 50297

    def prepare(s, extra=""):
        Image.open(s["image_paths"][0]).convert("RGB").save(TMP)
        ind = s.get("section_indication") or "None provided"
        q = f'Given the indication: "{ind}", write a structured findings section for the CXR.' + (" " + extra if extra else "")
        query = tok.from_list_format([{"image": TMP}, {"text": q}])
        conv = [{"from": "system", "value": "You are a helpful assistant."}, {"from": "human", "value": query}]
        ids = tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
        pos = torch.where(ids[0] == IMG)[0].cpu()
        assert len(pos) == comp["n_vis"] == 996
        state["expect_len"] = ids.shape[1]
        return ids, pos, ids.shape[1]

    def generate(ids):
        o = model.generate(ids, pad_token_id=tok.pad_token_id, **s04.GEN_CONFIG)
        return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip()
    forward = lambda ids: model(ids)

# ---------------- hooks ----------------
def cap3(m, i, o):
    h = o[0] if isinstance(o, tuple) else o
    if h.shape[1] > 1:
        assert h.shape[1] == state["expect_len"], f"prefill length {h.shape[1]} != expected {state['expect_len']}"
        if state["capture"] and "l3" not in state["cap"]:
            state["cap"]["l3"] = h[0, state["pos"].to(h.device), :].detach().float().cpu()
        if state["delta"] is not None and not state["applied"]:
            hm = h.clone(); hm[0, state["pos"].to(h.device), :] += state["delta"].to(h.device, h.dtype)
            state["applied"] = True
            return (hm,) + tuple(o[1:]) if isinstance(o, tuple) else hm
    return o
def cap31(m, i, o):
    h = o[0] if isinstance(o, tuple) else o
    if h.shape[1] > 1 and state["capture"] and "l31" not in state["cap"]:
        if a.model == "3b":      # exactly as the original 3B feature code: move to CPU, float, mean on CPU
            vis = h[0, state["pos"].to(h.device), :].detach().cpu().float()
            state["cap"]["l31"] = (vis.mean(dim=0) if a.probe == "visual" else h[0].detach().cpu().float().mean(dim=0)).numpy()
        else:                    # exactly as gen_features_8b.py (training features): float on GPU, mean, then CPU
            vis = h[0, state["pos"].to(h.device), :].detach().float()
            state["cap"]["l31"] = (vis.mean(0) if a.probe == "visual" else h[0].detach().float().mean(0)).cpu().numpy()
    return o
dec[a.steer_layer].register_forward_hook(cap3); dec[31].register_forward_hook(cap31)
assert a.steer_layer == comp.get("steer_layer", 3), "components were fitted for a different steering layer"
if a.split == "test": assert a.steer_layer == 3 and comp.get("pca_dims", 128) == 128, "extras are validation only"

FATAL_WORDS = ("cuda", "cublas", "cudnn", "out of memory", "nccl", "device-side", "illegal memory")
MAX_SHARD_ERRORS, MAX_ERRORS_IN_ROW = 3, 2
ERR_STATE = {"total": 0, "row": 0}

def gen_with(inp, pos, delta, key):
    state.update(pos=pos, capture=False, delta=delta, applied=False)
    try:
        with torch.no_grad():
            t = generate(inp)
    except (AssertionError, torch.cuda.OutOfMemoryError, KeyboardInterrupt, TypeError, IndexError, ValueError):
        raise                                   # pipeline bugs and OOM stop the shard (restart resumes)
    except Exception as e:                      # audit item 10: a failed generation is an (empty) output, counted
        msg = str(e)[:160]
        if any(w in msg.lower() for w in FATAL_WORDS):
            raise                               # GPU / CUDA-context faults are never recorded as outputs
        ERR_STATE["total"] += 1; ERR_STATE["row"] += 1
        if ERR_STATE["total"] > MAX_SHARD_ERRORS or ERR_STATE["row"] > MAX_ERRORS_IN_ROW:
            raise SystemExit(f"too many generation errors in this shard ({ERR_STATE['total']}); stopping, not recording")
        state["delta"] = None; GEN_ERRORS.append(dict(key=key, type=type(e).__name__, msg=msg))
        return ""
    ERR_STATE["row"] = 0
    if delta is not None: assert state["applied"], "steering hook did not fire"
    state["delta"] = None
    return t

# ---------------- main loop ----------------
t0, n, feats, GEN_ERRORS = time.time(), 0, {}, []
try:
    for i in todo:
        s = man[i]; t1 = time.time()
        inp, pos, _ = prepare(s)
        state.update(pos=pos, capture=True, cap={}, delta=None)
        with torch.no_grad():
            forward(inp)
        state["capture"] = False
        x = scp.transform(state["cap"]["l31"][None, :])
        scores = {p: float(probes[p].predict_proba(x)[0, 1]) for p in STEER_5}
        fired = [p for p in STEER_5 if scores[p] >= thr[p]]
        rec = dict(i=i, study_id=s["study_id"], probe_scores=scores, fired=fired, texts={}, delta_norm={}, targets=[])
        if a.cond == "othermap":
            rec["maps_used"] = other_maps(fired); rec["no_valid_control"] = bool(fired) and not rec["maps_used"]
        if a.split in ("val", "train"):
            rec["baseline"] = gen_with(inp, pos, None, "baseline")
        if a.save_feats:
            feats[i] = (state["cap"]["l3"].numpy(), state["cap"]["l31"])
        if a.cond == "prompt":                      # prompting has no lambda: one generation, stored under each lambda key
            rec["targets"] = fired
            if fired and lams:
                pinp, ppos, _ = prepare(s, PROMPT_EXTRA.format(", ".join(p.lower() for p in fired)))
                t = gen_with(pinp, ppos, None, "prompt")
                for lam in lams: rec["texts"][str(lam)] = t
            lams_here = []
        else:
            lams_here = lams
        for lam in lams_here:
            delta, targets = condition_delta(a.cond, state["cap"]["l3"], fired, comp, lam, i)
            rec["targets"] = targets
            if delta is not None:
                rec["texts"][str(lam)] = gen_with(inp, pos, delta, str(lam)); rec["delta_norm"][str(lam)] = float(delta.norm())
        rec["sec"] = round(time.time() - t1, 3); rec["gen_errors"] = list(GEN_ERRORS); GEN_ERRORS.clear()
        if a.model == "3b" and os.path.exists(TMP): os.remove(TMP)          # temp image deleted after each study
        if a.crash_after and n == a.crash_after:                            # simulated kill in the middle of a write
            sh.f.write(json.dumps(rec)[:40].encode()); sh.f.flush(); os._exit(3)
        sh.write(rec); n += 1
        if n % 50 == 0:
            el = time.time() - t0
            print(f"  {len(mine) - len(todo) + n}/{len(mine)} ({el / n:.2f} s/study, ETA {(len(todo) - n) * el / n / 60:.0f} min)", flush=True)
finally:
    if a.model == "3b" and os.path.exists(TMP): os.remove(TMP)
    if a.save_feats and feats:
        ks = sorted(feats)
        np.savez(f"{od}/feats_{os.getpid()}.npz", i=np.array(ks), l3=np.stack([feats[k][0] for k in ks]),
                 l31=np.stack([feats[k][1] for k in ks]))
print(f"DONE {name} shard {a.shard}: {n} new, {(time.time() - t0) / max(n, 1):.2f} s/study", flush=True)
