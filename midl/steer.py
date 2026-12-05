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
from common import W, E, STEER_5, load_manifest, findings_idx, val_subset, condition_delta, Shard

ap = argparse.ArgumentParser()
for k, d in [("--model", None), ("--split", None), ("--cond", "pare"), ("--lams", None), ("--comp", None),
             ("--probe", "visual"), ("--tag", "")]:
    ap.add_argument(k, default=d)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
PROMPT_EXTRA = "Pay particular attention to whether the following are present: {}."   # R8, wording needs Darsh's OK
comp = pickle.load(open(a.comp or f"{W}/refit/components_{a.model}.pkl", "rb"))
if a.lams:
    lams = [float(x) for x in a.lams.split(",")]
else:
    sel = json.load(open(f"{W}/selection/selected_lambda.json"))
    lams = [float(sel[a.model])]
if a.probe == "alltoken":
    pr = comp["alltoken_ablation"]; probes, thr, scp = pr["probes"], pr["thresholds"], pr["sc_probe"]
else:
    probes, thr, scp = comp["probes"], comp["thresholds"], comp["sc_probe"]

man = load_manifest(a.split)
idx = val_subset(load_manifest("val")) if a.split == "val" else findings_idx(man)
if a.limit: idx = idx[:a.limit]
mine = idx[a.shard::a.nshards]
name = f"{a.model}_{a.split}_{a.cond}{'_' + a.probe if a.probe != 'visual' else ''}{a.tag}"
od = f"{W}/runs/{name}/shard{a.shard:02d}of{a.nshards:02d}"
import hashlib, subprocess
RULES = "/mnt/raid/obed/Medical_MoE_Project/results_midl/RULES.md"
rules_hash = hashlib.sha256(open(RULES, "rb").read()).hexdigest()
if a.split == "test":                                    # QUALITY GATE: test runs only after the audit
    assert os.path.exists(f"{W}/AUDIT_PASSED"), "Test-set runs are blocked until midl_work/AUDIT_PASSED exists"
    frozen = open(f"{W}/RULES.sha256").read().split()[0]
    assert rules_hash == frozen, "RULES.md changed since it was frozen"
sh = Shard(f"{od}/records.jsonl")
todo = [i for i in mine if i not in sh.done]
_git = lambda *c: subprocess.run(["git", "-C", f"{W}/PARE-CXR", *c], capture_output=True, text=True).stdout.strip()
compf = a.comp or f"{W}/refit/components_{a.model}.pkl"
cfg = dict(args=vars(a), lams=lams, comp_file=compf, comp_sha256=hashlib.sha256(open(compf, "rb").read()).hexdigest()[:16],
           commit=_git("rev-parse", "HEAD"), dirty=bool(_git("status", "--porcelain", "midl")), rules_sha256=rules_hash,
           env_lock=json.load(open(f"{W}/env_lock_{'chexagent_env' if a.model == '8b' else 'chexagent3b'}.json"))["digest"],
           steer_layer=3, probe_layer=31, n_vis=comp["n_vis"], gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
           date=time.strftime("%Y-%m-%d %H:%M:%S"), prompt_extra=PROMPT_EXTRA if a.cond == "prompt" else None)
json.dump(cfg, open(f"{od}/config.json", "w"), indent=1)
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
        return inp, pos, None

    def generate(inp):
        o = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=512, temperature=1.0, top_p=1.0,
                           use_cache=True, pad_token_id=tok.pad_token_id)
        return tok.decode(o[0], skip_special_tokens=True).strip()
    forward = lambda inp: model(**inp)
    baseline_test = {}
    if a.split == "test":
        import glob
        for f in glob.glob(f"{W}/refit/8b/test/shard*/records.jsonl"):
            for line in open(f):
                r = json.loads(line); baseline_test[r["i"]] = r["candidate_findings"]
else:
    import importlib.util
    spec = importlib.util.spec_from_file_location("s04", f"{W}/PARE-CXR/scripts/04_baseline_3b.py")
    s04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s04)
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
        return ids, pos, ids.shape[1]

    def generate(ids):
        o = model.generate(ids, pad_token_id=tok.pad_token_id, **s04.GEN_CONFIG)
        return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip()
    forward = lambda ids: model(ids)
    saved = json.load(open(f"{E}/pare_13_3b/baseline_reports.json"))["results"]
    baseline_test = {i: r["candidate_findings"] for i, r in enumerate(saved)}

# ---------------- hooks ----------------
state = {"pos": None, "capture": False, "cap": {}, "delta": None, "applied": False}
def cap3(m, i, o):
    h = o[0] if isinstance(o, tuple) else o
    if h.shape[1] > 1:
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
        vis = h[0, state["pos"].to(h.device), :].detach().float()
        state["cap"]["l31"] = (vis.mean(0) if a.probe == "visual" else h[0].detach().float().mean(0)).cpu().numpy()
    return o
dec[3].register_forward_hook(cap3); dec[31].register_forward_hook(cap31)

def gen_with(inp, pos, delta):
    state.update(pos=pos, capture=False, delta=delta, applied=False)
    with torch.no_grad():
        t = generate(inp)
    if delta is not None: assert state["applied"], "steering hook did not fire"
    state["delta"] = None
    return t

# ---------------- main loop ----------------
t0, n = time.time(), 0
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
        rec = dict(i=i, study_id=s["study_id"], probe_scores=scores, fired=fired, texts={}, delta_norm={})
        if a.split == "val":
            rec["baseline"] = gen_with(inp, pos, None)
        for lam in lams:
            if a.cond == "prompt":
                if fired:
                    pinp, ppos, _ = prepare(s, PROMPT_EXTRA.format(", ".join(p.lower() for p in fired)))
                    rec["texts"][str(lam)] = gen_with(pinp, ppos, None)
                rec["targets"] = fired
                continue
            delta, targets = condition_delta(a.cond, state["cap"]["l3"], fired, comp, lam, i)
            rec["targets"] = targets
            if delta is not None:
                rec["texts"][str(lam)] = gen_with(inp, pos, delta); rec["delta_norm"][str(lam)] = float(delta.norm())
        if a.split == "test":
            rec["baseline_ref"] = "8b_refit_pass" if a.model == "8b" else "3b_saved"
        rec["sec"] = round(time.time() - t1, 3)
        if a.model == "3b" and os.path.exists(TMP): os.remove(TMP)          # temp image deleted after each study
        sh.write(rec); n += 1
        if n % 50 == 0:
            el = time.time() - t0
            print(f"  {len(mine) - len(todo) + n}/{len(mine)} ({el / n:.2f} s/study, ETA {(len(todo) - n) * el / n / 60:.0f} min)", flush=True)
finally:
    if a.model == "3b" and os.path.exists(TMP): os.remove(TMP)
print(f"DONE {name} shard {a.shard}: {n} new, {(time.time() - t0) / max(n, 1):.2f} s/study", flush=True)
