"""Merger diagnostic on the MIDL TEST outputs (aggregates only) -> results_midl/diag_merger.md
For every merged condition and both models, re-runs the paper merger's logic step by step (an instrumented copy of
pare.safe_merger.safe_merge_negation_aware; the merged text is asserted identical to the evaluated one) to recover
which chunk was appended for which pathology, then measures each appended chunk with a markup-aware sentence splitter:
appends per pathology, % with >1 sentence, mean sentences, % repeating a baseline sentence, % containing a negation,
% containing markup. Usage: diag_merger.py --model {8b,3b}  (GPU for CheXbert)."""
import os, sys, re, json, glob, argparse, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, CACHE, MERGER, W, PROJ, REPO, STEER_5, IDX, load_manifest, clean
from sidesize_rules import parse
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
from f1chexbert import F1CheXbert
S = F1CheXbert(device="cuda:0"); LCACHE = {}
def lab_sent(s):
    if s not in LCACHE: LCACHE[s] = sm._label_sentence(s, S)
    return LCACHE[s]

def merge_detail(b, st, fired):
    """Same decisions as safe_merge_negation_aware; returns (merged, {pathology: appended chunk})."""
    neg = set()
    if b.strip():
        cls = S.get_label(b.strip(), mode="classification"); neg = {p for p in fired if cls[sm.LABEL_TO_IDX[p]] == 0}
    keep = [p for p in fired if p not in neg]
    if not b.strip() or not st.strip(): return b, {}
    bl, sl = sm._chexbert_label_report(b, S), sm._chexbert_label_report(st, S)
    new = [p for p in keep if bl.get(p, 0) != 1 and sl.get(p, 0) == 1]
    if not new: return b, {}
    sents = (sm._split_sentences_v2 if MERGER == "v2" else sm._split_sentences)(st)
    if not sents: return b, {}
    labs = [lab_sent(s) for s in sents]; used, out = set(), {}
    for p in new:
        c = [j for j in range(len(sents)) if labs[j] is not None and labs[j].get(p, 0) == 1 and j not in used]
        if c: out[p] = sents[c[0]]; used.add(c[0])
    m = b.rstrip()
    if out:
        if not m.endswith("."): m += "."
        m += " " + " ".join(out.values())
        if not m.endswith("."): m += "."
    return m, out

MARK = re.compile(r"\*\*|\[[^\]]*\]")
def proper_split(t):                          # strip markup, split on sentence-ending punctuation
    t = MARK.sub(" ", t or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", t).strip()) if re.search(r"[A-Za-z]{3}", s)]
norm = lambda s: re.sub(r"[^a-z ]", "", s.lower()).strip()
NEG = re.compile(r"\b(no|not|without|negative for|free of|resolved|resolution of|absence of|clear of)\b", re.I)

T = json.load(open(f"{CACHE}/{a.model}_test_texts.json")); idx = T["study_index"]; B = T["texts"]["baseline"]
te = load_manifest("test"); REF = [te[i]["section_findings"] or "" for i in idx]
LREF = np.load(f"{CACHE}/{a.model}_test_labels.npz")["ref"]
conds = ["pare", "mean", "random", "nogate", "othermap", "prompt"] + (["pare_alltoken"] if a.model == "8b" else [])
lam = json.load(open(f"{RES}/eval/{a.model}_test.json"))["lam"]; LK = str(float(lam))
md = [f"## {a.model.upper()} (test, λ = {lam})", "",
      f"Raw steered outputs containing markup ('**' or '[...]'): " + ", ".join(
          f"{c} {np.mean([bool(MARK.search(t or '')) for t in T['texts'][c + '_raw']]):.1%}" for c in conds) +
      f"; baseline {np.mean([bool(MARK.search(t or '')) for t in B]):.1%}", "",
      "| Condition | Pathology | appends | >1 sentence | mean sentences | repeats a baseline sentence | contains negation | contains markup |",
      "|---|---|---|---|---|---|---|---|"]
summary = {}
for c in conds:
    rows = {}
    for f in glob.glob(f"{W}/runs/{a.model}_test_{c}/shard*/records.jsonl"):
        for l in open(f): r = json.loads(l); rows[r["i"]] = r
    merged_cached = T["texts"][f"{c}_merged"]; per = {p: [] for p in STEER_5}; mism = 0
    for k, i in enumerate(idx):
        r = rows[i]; st = r["texts"].get(LK)
        if st is None: continue
        m, out = merge_detail(B[k], st, list(r["targets"]))
        mism += m != merged_cached[k]
        bset = {norm(s) for s in proper_split(B[k])}
        for p, chunk in out.items():
            ss = proper_split(chunk)
            rp, ap = parse(REF[k], p), parse(MARK.sub(" ", chunk), p)
            per[p].append((len(ss), any(norm(s) in bset for s in ss), bool(NEG.search(MARK.sub(" ", chunk))), bool(MARK.search(chunk)),
                           bool(ap[1]), bool(ap[2]), rp[0] and bool(rp[1]) and bool(ap[1]), rp[0] and bool(rp[1]) and ap[1] == rp[1],
                           rp[0] and bool(rp[2]) and bool(ap[2]), rp[0] and bool(rp[2]) and ap[2] == rp[2], int(LREF[k, IDX[p]] == 1)))
    assert mism == 0, f"{c}: instrumented merger differs from the evaluated merge in {mism} studies"
    allx = [x for p in STEER_5 for x in per[p]]
    summary[c] = {}
    for p in STEER_5 + ["ALL"]:
        X = allx if p == "ALL" else per[p]
        if not X: md.append(f"| {c} | {p} | 0 | | | | | |"); summary[c][p] = dict(appends=0); continue
        n = np.array(X, dtype=float)
        md.append(f"| {c} | {'**all**' if p == 'ALL' else p} | {len(X)} | {np.mean(n[:, 0] > 1):.1%} | {n[:, 0].mean():.2f} | "
                  f"{n[:, 1].mean():.1%} | {n[:, 2].mean():.1%} | {n[:, 3].mean():.1%} |")
        sd_n, sz_n = int(n[:, 6].sum()), int(n[:, 8].sum())
        summary[c][p] = dict(appends=len(X), exactly_one=float(np.mean(n[:, 0] == 1)), multi=float(np.mean(n[:, 0] > 1)),
                             mean_sentences=float(n[:, 0].mean()), repeats_baseline=float(n[:, 1].mean()),
                             negation=float(n[:, 2].mean()), markup=float(n[:, 3].mean()),
                             side_stated=float(n[:, 4].mean()), size_stated=float(n[:, 5].mean()),
                             side_both_stated=sd_n, side_agree=float(n[:, 7].sum() / sd_n) if sd_n else None,
                             size_both_stated=sz_n, size_agree=float(n[:, 9].sum() / sz_n) if sz_n else None,
                             confirmed=int(n[:, 10].sum()))
md.append("")
OUTD = f"{RES}/merger_fix" if MERGER == "v1" else RES; os.makedirs(OUTD, exist_ok=True)
open(f"{OUTD}/diag_merger_{a.model}.md", "w").write("\n".join(md) + "\n")
json.dump(dict(model=a.model, merger=MERGER, lam=lam, conditions=summary), open(f"{OUTD}/diag_merger_{a.model}.json", "w"), indent=1)
print("\n".join(md))
