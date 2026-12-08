"""Final qualitative figure: fills the rows of render_examples.py (layout untouched) for the three selections already
made by RULES_extras X5/X6 (midl_work/figures/fig_examples_selection.json): A pleural effusion, B atelectasis,
C edema failure. Frontal X-rays go to temporary PNGs in /tmp/pare_midl/ that are deleted afterwards.
Prints only render()'s own one-line output (plus an assertion message if a check fails). No text, IDs or images."""
import os, sys, re, json, glob, importlib.util, contextlib, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, CACHE, REPO, RES, MERGER, IDX, clean, load_manifest
from sidesize_rules import parse
assert MERGER == "v2"
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
import torch
with contextlib.redirect_stdout(io.StringIO()):
    from f1chexbert import F1CheXbert
    S = F1CheXbert(device="cuda:0" if torch.cuda.is_available() else "cpu")
from PIL import Image

def merge_detail(b, st, fired):                 # same decisions as safe_merge_negation_aware with the v2 splitter
    if not b.strip() or not st.strip(): return b, {}
    cls = S.get_label(b.strip(), mode="classification"); neg = {p for p in fired if cls[sm.LABEL_TO_IDX[p]] == 0}
    keep = [p for p in fired if p not in neg]
    bl, sl = sm._chexbert_label_report(b, S), sm._chexbert_label_report(st, S)
    new = [p for p in keep if bl.get(p, 0) != 1 and sl.get(p, 0) == 1]
    sents = sm._split_sentences_v2(st) if new else []
    labs = [sm._label_sentence(s, S) for s in sents]; used, out = set(), {}
    for p in new:
        c = [j for j in range(len(sents)) if labs[j] is not None and labs[j].get(p, 0) == 1 and j not in used]
        if c: out[p] = sents[c[0]]; used.add(c[0])
    m = b.rstrip()
    if out:
        if not m.endswith("."): m += "."
        m += " " + " ".join(out.values())
        if not m.endswith("."): m += "."
    return m, out

TEMPLATES = {"Atelectasis": "There is atelectasis.", "Cardiomegaly": "The heart is enlarged.",
             "Consolidation": "There is consolidation.", "Edema": "There is pulmonary edema.",
             "Pleural Effusion": "There is a pleural effusion."}
SIDE_W = r"\b(left|right|bilateral|both|bibasilar|bibasal)\b"
SIZE_W = r"\b(trace|small|tiny|minimal|mild|minimally|mildly|moderate|moderately|large|severe|severely|extensive|massive)\b"
def facet(name, rv, av):
    if rv and av: return f"{name} matches" if rv == av else f"{name} differs"
    if av: return f"no {name} in reference"
    return f"no {name} stated"

te = load_manifest("test"); T = json.load(open(f"{CACHE}/8b_test_texts.json")); idx = T["study_index"]
B, MG = T["texts"]["baseline"], T["texts"]["pare_merged"]
sel = json.load(open(f"{W}/figures/fig_examples_selection.json"))
picks = [(sel["chosen"][0], "A", "Pleural effusion, recovered", "success"),
         (sel["chosen"][1], "B", "Atelectasis, recovered", "success"),
         (sel["failure"], "C", "Failure case: edema", "failure")]
assert [p[0]["p"] for p in picks] == ["Pleural Effusion", "Atelectasis", "Edema"], "selections differ from A/B/C"
need = {p[0]["i"] for p in picks}; rec = {}
for f in glob.glob(f"{W}/runs/8b_test_pare/shard*of04/records.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["i"] in need: rec[r["i"]] = r
LK = str(float(json.load(open(f"{RES}/eval/8b_test.json"))["lam"]))
TMP = "/tmp/pare_midl"; os.makedirs(TMP, exist_ok=True)
rows, tmps = [], []
try:
    for s, lab, title, kind in picks:
        i, p = s["i"], s["p"]; k = idx.index(i); rr = rec[i]; fail = kind == "failure"
        m, out = merge_detail(B[k], rr["texts"][LK], list(rr["targets"]))
        assert m == MG[k] and p in out, "re-derived merge differs from the evaluated v2 merge"
        bc = S.get_label(B[k].strip(), mode="classification")[IDX[p]] if B[k].strip() else ""
        assert bc == "", f"row {lab}: the baseline does mention {p.lower()} (as absent), so '[not mentioned]' would be wrong"
        pare = clean(out[p]); ref_full = te[i]["section_findings"] or ""
        ref = next((clean(x) for x in sm._split_sentences_v2(ref_full) if parse(x, p)[0]), None)
        assert fail or ref, f"row {lab}: no positive reference sentence"
        rp, ap = parse(ref_full, p), parse(pare, p)
        hl = []
        if not fail:
            rw, pw = set(re.findall(SIDE_W, ref.lower())), set(re.findall(SIDE_W, pare.lower()))
            zw, qw = set(re.findall(SIZE_W, ref.lower())), set(re.findall(SIZE_W, pare.lower()))
            if rp[1] and ap[1] == rp[1]: hl += sorted(rw & pw)
            if rp[2] and ap[2] == rp[2]: hl += sorted(zw & qw)
        score = rr["probe_scores"][p]
        footer = (f"probe score {score:.2f}   •   not confirmed by the reference" if fail else
                  f"probe score {score:.2f}   •   {facet('side', rp[1], ap[1])}   •   {facet('size', rp[2], ap[2])}")
        img = f"{TMP}/fx_{lab}_{os.getpid()}.png"; tmps.append(img)
        Image.open(te[i]["image_paths"][0]).convert("L").save(img)
        rows.append(dict(label=lab, title=title, kind=kind, image=img,
                         reference="[edema not reported]" if fail else ref,
                         baseline=f"[{p.lower()} not mentioned]", pare=pare, template=TEMPLATES[p],
                         highlight=hl, footer=footer))
    from render_examples import render
    render(rows, f"{W}/figures/fig_examples")
finally:
    for f in tmps:
        if os.path.exists(f): os.remove(f)
