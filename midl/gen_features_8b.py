"""8B pass: baseline report (optional) + features at prefill, for studies WITH findings of one split.
Features per study: L3 visual tokens (128 x 4096, fp16), L31 visual mean (4096), L31 all-token mean (4096).
Sharded + resumable (chunk of 50 = checkpoint). Prints progress counts and timing only.

usage: gen_features_8b.py --split {train,val,test} --shard K --nshards N [--generate 0/1] [--limit 20] [--out DIR]"""
import os, sys, json, time, argparse, glob
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, load_manifest, findings_idx, Shard

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--generate", type=int, default=1)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=f"{W}/refit/8b")
a = ap.parse_args()
N_VIS, CK = 128, "StanfordAIMI/CheXagent-8b"
man = load_manifest(a.split)
idx = findings_idx(man)
if a.limit: idx = idx[:a.limit]
mine = idx[a.shard::a.nshards]
od = f"{a.out}/{a.split}/shard{a.shard:02d}of{a.nshards:02d}"
sh = Shard(f"{od}/records.jsonl")
todo = [i for i in mine if i not in sh.done]
import subprocess, hashlib
_g = lambda *c: subprocess.run(["git", "-C", f"{W}/PARE-CXR", *c], capture_output=True, text=True).stdout.strip()
json.dump(dict(args=vars(a), commit=_g("rev-parse", "HEAD"), dirty=bool(_g("status", "--porcelain", "midl")),
               rules_sha256=hashlib.sha256(open("/mnt/raid/obed/Medical_MoE_Project/results_midl/RULES.md", "rb").read()).hexdigest(),
               env_lock=json.load(open(f"{W}/env_lock_chexagent_env.json"))["digest"], layers=[3, 31], n_vis=N_VIS,
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), date=time.strftime("%Y-%m-%d %H:%M:%S"), done_before=len(mine) - len(todo)),
          open(f"{od}/config_start_{time.strftime('%Y%m%d_%H%M%S')}.json", "w"), indent=1)
print(f"[{a.split} shard {a.shard}/{a.nshards}] assigned {len(mine)}, done {len(mine)-len(todo)}, todo {len(todo)}", flush=True)
if not todo: sys.exit(0)

from transformers import AutoModelForCausalLM, AutoProcessor
model = AutoModelForCausalLM.from_pretrained(CK, torch_dtype=torch.float16, trust_remote_code=True).to("cuda:0").eval()
proc = AutoProcessor.from_pretrained(CK, trust_remote_code=True); tok = proc.tokenizer
if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
dec = model.language_model.model.layers
cap = {}
def hk(name):
    def f(m, inp, o):
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] > 1 and name not in cap:          # prefill only, first call
            if name == "l3": cap["l3"] = h[0, :N_VIS, :].detach().cpu().half().numpy()
            else:
                cap["l31v"] = h[0, :N_VIS, :].detach().float().mean(0).cpu().numpy()
                cap["l31a"] = h[0].detach().float().mean(0).cpu().numpy()
        return o
    return f
dec[3].register_forward_hook(hk("l3")); dec[31].register_forward_hook(hk("l31"))

buf, recs, t0, n = {"i": [], "l3": [], "l31v": [], "l31a": []}, [], time.time(), 0
def flush():
    if not recs: return
    ks = [int(os.path.basename(f)[6:11]) for f in glob.glob(f"{od}/chunk_*.npz")]
    k = max(ks) + 1 if ks else 0                       # never reuse a chunk number
    tmp = f"{od}/chunk_{k:05d}.npz.tmp"
    with open(tmp, "wb") as fh:                        # atomic: a killed run leaves only a .tmp, never a broken chunk
        np.savez(fh, i=np.array(buf["i"]), l3=np.stack(buf["l3"]), l31v=np.stack(buf["l31v"]), l31a=np.stack(buf["l31a"]))
    os.replace(tmp, f"{od}/chunk_{k:05d}.npz")
    for r in recs: sh.write(r)
    for v in buf.values(): v.clear()
    recs.clear()

for i in todo:
    s = man[i]; cap.clear()
    imgs = [Image.open(p).convert("RGB") for p in s["image_paths"]]
    ind = s["section_indication"] or "None provided"
    prompt = f' USER: <s>Given the indication: "{ind}", write a structured findings section for the CXR. ASSISTANT: <s>'
    inp = proc(images=imgs, text=prompt, return_tensors="pt")
    for k, v in inp.items():
        if isinstance(v, torch.Tensor):
            inp[k] = v.to("cuda:0") if v.dtype in (torch.long, torch.int) else v.to("cuda:0", dtype=torch.float16)
    t1 = time.time()
    with torch.no_grad():
        if a.generate:
            o = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=512, temperature=1.0, top_p=1.0,
                               use_cache=True, pad_token_id=tok.pad_token_id)
            text = tok.decode(o[0], skip_special_tokens=True).strip()
        else:
            model(**inp); text = None
    assert "l3" in cap and "l31v" in cap
    buf["i"].append(i); buf["l3"].append(cap["l3"]); buf["l31v"].append(cap["l31v"]); buf["l31a"].append(cap["l31a"])
    recs.append(dict(i=i, study_id=s["study_id"], candidate_findings=text, sec=round(time.time() - t1, 3)))
    n += 1
    if len(recs) >= 50: flush()
    if n % 200 == 0:
        el = time.time() - t0
        print(f"  {len(mine)-len(todo)+n}/{len(mine)} ({el/n:.2f} s/study, ETA {(len(todo)-n)*el/n/60:.0f} min)", flush=True)
flush()
print(f"DONE {a.split} shard {a.shard}: {n} new, {(time.time()-t0)/max(n,1):.2f} s/study", flush=True)
