"""RULES_extras X5 (qualitative examples) and X6 (failure case) from the CheXagent-8B v2 test outputs.
Writes midl_work/figures/fig_examples.{pdf,png}, fig_failure.{pdf,png} and the selection record (never printed).
Prints ONLY: candidate counts, the score of each chosen example, the chosen pathologies, whether (C) is the fig2_v2
case, and that the files were saved. No text, IDs or images are printed. Usage: fig_examples.py (GPU for CheXbert)."""
import os, sys, re, json, glob, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, RES, CACHE, REPO, MERGER, STEER_5, IDX, clean, load_manifest
from sidesize_rules import parse
assert MERGER == "v2"
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
from f1chexbert import F1CheXbert
S = F1CheXbert(device="cuda:0"); LC = {}
def lab(s):
    if s not in LC: LC[s] = sm._label_sentence(s, S)
    return LC[s]
def rrg_clean(t):
    t = clean(t).lower() if t else ""
    if not t: return [0] * 14
    raw = S.get_label(t, mode="rrg"); return [int(raw[j]) if j < len(raw) and raw[j] != "" else 0 for j in range(14)]

def merge_detail(b, st, fired):                 # identical decisions to safe_merge_negation_aware with the v2 splitter
    if not b.strip() or not st.strip(): return b, {}
    cls = S.get_label(b.strip(), mode="classification"); neg = {p for p in fired if cls[sm.LABEL_TO_IDX[p]] == 0}
    keep = [p for p in fired if p not in neg]
    bl, sl = sm._chexbert_label_report(b, S), sm._chexbert_label_report(st, S)
    new = [p for p in keep if bl.get(p, 0) != 1 and sl.get(p, 0) == 1]
    if not new: return b, {}
    sents = sm._split_sentences_v2(st)
    if not sents: return b, {}
    labs = [lab(s) for s in sents]; used, out = set(), {}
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
REGION = {"Pleural Effusion": r"pleura|effusion|costophrenic|pneumothorax", "Atelectasis": r"atelecta|lung|bas(e|al|ilar)|opacit",
          "Cardiomegaly": r"heart|cardi|mediastin", "Edema": r"edema|vascula|congest|interstiti", "Consolidation": r"consolid|opacit|pneumonia"}

te = load_manifest("test"); T = json.load(open(f"{CACHE}/8b_test_texts.json")); idx = T["study_index"]
B, MG, TM = T["texts"]["baseline"], T["texts"]["pare_merged"], T["texts"]["probe_template"]
REF = np.load(f"{CACHE}/8b_test_labels.npz")["ref"]
cut = json.load(open(f"{RES}/eval/summary_extras.json"))["8b"]["top_tertile"]["cut"]
rec = {}
for f in glob.glob(f"{W}/runs/8b_test_pare/shard*of04/records.jsonl"):
    for l in open(f): r = json.loads(l); rec[r["i"]] = r
lam = json.load(open(f"{RES}/eval/8b_test.json"))["lam"]; LK = str(float(lam))
sid_num = lambda i: int(str(te[i]["study_id"]).lstrip("s"))

cands, fails, mism = [], [], 0
for k, i in enumerate(idx):
    r = rec[i]; st = r["texts"].get(LK)
    if st is None: continue
    m, out = merge_detail(B[k], st, list(r["targets"]))
    mism += m != MG[k]
    if not out: continue
    bcls = S.get_label(B[k].strip(), mode="classification") if B[k].strip() else [""] * 14
    for p, sent in out.items():
        s_clean = clean(sent)
        if REF[k, IDX[p]] != 1:
            fails.append(dict(k=k, i=i, p=p, sent=s_clean, score=r["probe_scores"][p], sid=sid_num(i))); continue
        if bcls[IDX[p]] != "" or len(sm._split_sentences_v2(sent)) != 1 or rrg_clean(sent)[IDX[p]] != 1: continue
        if TEMPLATES[p] not in TM[k][len(B[k].rstrip()):]: continue
        rp, ap = parse(te[i]["section_findings"] or "", p), parse(s_clean, p)
        if (rp[1] and ap[1] and rp[1] != ap[1]) or (rp[2] and ap[2] and rp[2] != ap[2]): continue      # contradiction
        sc = 2 * bool(rp[1] and ap[1] == rp[1]) + 2 * bool(rp[2] and ap[2] == rp[2]) + int(r["probe_scores"][p] >= cut) \
            + int(len(clean(B[k]).split()) <= 60)
        cands.append(dict(k=k, i=i, p=p, sent=s_clean, score=sc, sid=sid_num(i), side_ok=bool(rp[1] and ap[1] == rp[1]),
                          size_ok=bool(rp[2] and ap[2] == rp[2]), side_stated=bool(ap[1]), size_stated=bool(ap[2])))
assert mism == 0, f"instrumented merge differs from the evaluated v2 merge in {mism} studies"
best = lambda L: sorted(L, key=lambda c: (-c["score"], c["sid"]))[0] if L else None
A = best([c for c in cands if c["p"] == "Pleural Effusion"])
Bx = best([c for c in cands if c["p"] in ("Atelectasis", "Cardiomegaly")])
C = best([c for c in cands if c["p"] == "Edema"])
F = sorted(fails, key=lambda c: (-c["score"], c["sid"]))[0] if fails else None
print(f"X5 candidates: {len(cands)} (" + ", ".join(f"{p} {sum(c['p'] == p for c in cands)}" for p in STEER_5) + f"); X6 candidates: {len(fails)}")

# ---------------- rendering ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams["font.family"] = "DejaVu Sans"
GREEN, ORANGE = "#1a7f37", "#d9822b"
SIDE_W = r"\b(left|right|bilateral|both|bibasilar|bibasal)\b"
SIZE_W = r"\b(trace|small|tiny|minimal|mild|minimally|mildly|moderate|moderately|large|severe|severely|extensive|massive)\b"

def sentences(t): return sm._split_sentences_v2(t or "")
def ref_sentence(text, p):
    for s in sentences(text):
        if parse(s, p)[0]: return clean(s)
    for s in sentences(text):
        if re.search(KEYP[p], s.lower()): return clean(s)
    return "(not mentioned)"
KEYP = {"Atelectasis": r"atelecta", "Cardiomegaly": r"cardiomegaly|heart|cardiac", "Consolidation": r"consolidat",
        "Edema": r"edema", "Pleural Effusion": r"effusion"}
def baseline_short(text, p):
    ss = [clean(s) for s in sentences(text)]
    rel = [s for s in ss if re.search(REGION[p], s.lower())][:2] or ss[:1]
    out = " [...] ".join(rel)
    if len(rel) < len(ss): out = ("[...] " if ss and rel and ss[0] != rel[0] else "") + out + " [...]"
    return out

def rich(fig, x, y, text, width, color="black", bold_words=(), size=7.5):
    """Draw text word by word, wrapping at `width` (figure fraction); words in bold_words are bold. Returns next y."""
    r = fig.canvas.get_renderer(); xx, line_h = x, size / 72 / fig.get_figheight() * 1.35
    for w in text.split():
        bw = re.sub(r"[^a-z]", "", w.lower()) in bold_words
        t = fig.text(xx, y, w + " ", fontsize=size, color=color, weight="bold" if bw else "normal", va="top")
        wd = t.get_window_extent(r).width / fig.get_figwidth() / fig.dpi
        if xx + wd > x + width and xx > x:
            t.remove(); xx, y = x, y - line_h
            t = fig.text(xx, y, w + " ", fontsize=size, color=color, weight="bold" if bw else "normal", va="top")
        xx += wd
    return y - line_h

def render(rows, path):
    H = 2.15 * len(rows)
    fig = plt.figure(figsize=(7.2, H), dpi=200)
    for n, c in enumerate(rows):
        i, k, p = c["i"], c["k"], c["p"]; top = 1 - n / len(rows); hrow = 1 / len(rows)
        ax = fig.add_axes([0.01, top - hrow + 0.02 * hrow, 0.2, hrow * 0.94])
        ax.imshow(Image.open(te[i]["image_paths"][0]).convert("L"), cmap="gray"); ax.axis("off")
        refs = ref_sentence(te[i]["section_findings"] or "", p)
        rp, ap = parse(te[i]["section_findings"] or "", p), parse(c["sent"], p)
        match = set()
        if rp[1] and ap[1] == rp[1]: match |= {w for w in re.findall(SIDE_W, (refs + " " + c["sent"]).lower())}
        if rp[2] and ap[2] == rp[2]: match |= {w for w in re.findall(SIZE_W, (refs + " " + c["sent"]).lower())}
        x0, wd, y = 0.235, 0.75, top - 0.04 * hrow
        for head, txt, col in (("Reference", refs, "black"), ("Baseline (CheXagent-8B)", baseline_short(B[k], p), "black"),
                               ("PARE adds", c["sent"], GREEN), ("Probe + template adds", TEMPLATES[p], ORANGE)):
            fig.text(x0, y, head, fontsize=7.5, weight="bold", color=col, va="top"); y -= 0.075 * hrow
            y = rich(fig, x0 + 0.01, y, txt, wd - 0.01, color=col, bold_words=match) - 0.02 * hrow
        conf = REF[k, IDX[p]] == 1
        mark = lambda ok, stated, ref_has: ("✓" if ok else ("✗" if stated and ref_has else "–"))
        tick = (f"{'✓' if conf else '✗'} {p.lower()}   {mark(rp[1] and ap[1] == rp[1], bool(ap[1]), bool(rp[1]))} side   "
                f"{mark(rp[2] and ap[2] == rp[2], bool(ap[2]), bool(rp[2]))} size")
        fig.text(x0, y, tick, fontsize=7.5, va="top", color=GREEN if conf else "#b42318", weight="bold")
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png"); plt.close(fig)

os.makedirs(f"{W}/figures", exist_ok=True)
rows = [c for c in (A, Bx, C) if c]
render(rows, f"{W}/figures/fig_examples")
if F: render([F], f"{W}/figures/fig_failure")
prev = json.load(open(f"{W}/figures/fig2_v2_example.json")) if os.path.exists(f"{W}/figures/fig2_v2_example.json") else None
json.dump(dict(rule="RULES_extras X5/X6", chosen=[{k: v for k, v in c.items() if k in ("i", "p", "score", "side_ok", "size_ok")} for c in rows],
               failure={k: v for k, v in F.items() if k in ("i", "p")} if F else None), open(f"{W}/figures/fig_examples_selection.json", "w"))
for tag, c in (("A", A), ("B", Bx), ("C", C)):
    print(f"({tag}) " + (f"{c['p']}: score {c['score']}/6 (same side {c['side_ok']}, same size {c['size_ok']})" if c else "no candidate"))
if C and prev: print(f"(C) is the fig2_v2 case: {str(prev.get('sid')) == str(C['sid']) and prev.get('p') == C['p']}")
print(f"X6 failure: {F['p'] if F else 'none'}, probe score {F['score']:.3f}" if F else "X6 failure: none")
print("saved midl_work/figures/fig_examples.pdf/.png" + (" and fig_failure.pdf/.png" if F else ""))
