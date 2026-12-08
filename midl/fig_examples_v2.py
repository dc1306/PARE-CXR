"""Publication version of the qualitative figure (RULES_extras X5/X6 selections unchanged, read from
midl_work/figures/fig_examples_selection.json): rows (A) X5 pleural effusion, (B) X5 atelectasis/cardiomegaly pick,
(C) the X6 failure case. Writes midl_work/figures/fig_examples.{pdf,png} (vector PDF, embedded fonts).
Prints ONLY: saved, figure size, the font check, and which lines (if any) had to be trimmed. Never prints text, IDs
or images."""
import os, sys, re, json, glob, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, CACHE, REPO, RES, MERGER, IDX, clean, load_manifest
from sidesize_rules import parse
assert MERGER == "v2"
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
from f1chexbert import F1CheXbert
import torch
S = F1CheXbert(device="cuda:0" if torch.cuda.is_available() else "cpu")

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

te = load_manifest("test"); T = json.load(open(f"{CACHE}/8b_test_texts.json")); idx = T["study_index"]
B, MG = T["texts"]["baseline"], T["texts"]["pare_merged"]
sel = json.load(open(f"{W}/figures/fig_examples_selection.json"))
rows = [dict(i=sel["chosen"][0]["i"], p=sel["chosen"][0]["p"], fail=False),
        dict(i=sel["chosen"][1]["i"], p=sel["chosen"][1]["p"], fail=False),
        dict(i=sel["failure"]["i"], p=sel["failure"]["p"], fail=True)]
assert rows[0]["p"] == "Pleural Effusion" and rows[2]["p"] == "Edema"
need = {r["i"] for r in rows}; rec = {}
for f in glob.glob(f"{W}/runs/8b_test_pare/shard*of04/records.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["i"] in need: rec[r["i"]] = r
LK = str(float(json.load(open(f"{RES}/eval/8b_test.json"))["lam"]))
for r in rows:
    k = idx.index(r["i"]); rr = rec[r["i"]]; r["k"] = k
    m, out = merge_detail(B[k], rr["texts"][LK], list(rr["targets"]))
    assert m == MG[k] and r["p"] in out, "re-derived merge differs from the evaluated v2 merge"
    r["pare"] = clean(out[r["p"]]); r["score"] = rr["probe_scores"][r["p"]]
    bc = S.get_label(B[k].strip(), mode="classification")[IDX[r["p"]]] if B[k].strip() else ""
    r["base_tag"] = "[not mentioned]" if bc == "" else "[mentioned as absent]"
    ref = te[r["i"]]["section_findings"] or ""
    r["ref"] = next((clean(s) for s in sm._split_sentences_v2(ref) if parse(s, r["p"])[0]), None)
    rp, ap = parse(ref, r["p"]), parse(r["pare"], r["p"])
    r["side_ok"], r["size_ok"] = bool(rp[1] and ap[1] == rp[1]), bool(rp[2] and ap[2] == rp[2])
    match = set()
    if not r["fail"]:
        both = (r["ref"] or "") + " " + r["pare"]
        if r["side_ok"]: match |= set(re.findall(SIDE_W, both.lower()))
        if r["size_ok"]: match |= set(re.findall(SIZE_W, both.lower()))
    r["match"] = match
    assert r["fail"] or r["ref"], "no positive reference sentence found"

# ---------------- rendering ----------------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image
plt.rcParams.update({"font.family": ["STIXGeneral", "DejaVu Serif"], "font.size": 8, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "mathtext.fontset": "stix"})
from matplotlib.ft2font import FT2Font
stix = FT2Font(font_manager.findfont("STIXGeneral"))
tick_ok = all(stix.get_char_index(ord(c)) for c in "✓×·…")
TICK, CROSS = ("✓", "×") if tick_ok else ("yes", "no")      # STIX has no ✗; × keeps one font
GREEN, ORANGE, GRAY = "#1a7f37", "#c2410c", "#6b7280"
FW, FH, PT = 6.3, 5.5, 8
LH = PT * 1.25 / 72                               # line height, inches
fig = plt.figure(figsize=(FW, FH), dpi=300, facecolor="white")
R = fig.canvas.get_renderer(); _wc = {}
def wwidth(s, weight="normal", style="normal"):
    key = (s, weight, style)
    if key not in _wc:
        t = fig.text(0, 0, s, fontsize=PT, weight=weight, style=style); _wc[key] = t.get_window_extent(R).width / fig.dpi; t.remove()
    return _wc[key]
SP = wwidth("a b") - wwidth("ab")

def layout(tokens, width):
    """tokens: list of (word, weight, style, underline). Returns lines of (x_offset, token)."""
    lines, cur, x = [], [], 0.0
    for tk in tokens:
        w = wwidth(tk[0], tk[1], tk[2])
        if cur and x + w > width: lines.append(cur); cur, x = [], 0.0
        cur.append((x, tk)); x += w + SP
    if cur: lines.append(cur)
    return lines

def fit2(sentence, width, match, bold_match):
    """Tokens for a sentence, trimmed to <= 2 lines at a clause boundary (else a word boundary) with an ellipsis."""
    words = sentence.split()
    tok = lambda ws, ell: [(w, "bold" if bold_match and re.sub(r"[^a-z]", "", w.lower()) in match else "normal", "normal",
                             bold_match and re.sub(r"[^a-z]", "", w.lower()) in match) for w in ws] + ([("…", "normal", "normal", False)] if ell else [])
    if len(layout(tok(words, False), width)) <= 2: return tok(words, False), False
    clause = [j for j in range(1, len(words)) if words[j - 1].endswith((",", ";", ":")) or words[j].lower() in ("and", "with", "which", "but", "or")]
    for cands in (clause, list(range(1, len(words)))):
        for j in sorted(cands, reverse=True):
            ws = words[:j]; ws[-1] = ws[-1].rstrip(",;:")
            if len(layout(tok(ws, True), width)) <= 2: return tok(ws, True), True
    raise SystemExit("could not trim a sentence to two lines")

def draw(lines, x0, y, color):
    for ln in lines:
        for dx, (w, weight, style, ul) in ln:
            fig.text((x0 + dx) / FW, y / FH, w, fontsize=PT, weight=weight, style=style, color=color, va="baseline")
            if ul:
                yy = (y - 1.3 / 72) / FH
                fig.add_artist(Line2D([(x0 + dx) / FW, (x0 + dx + wwidth(w, weight, style)) / FW], [yy, yy], color=color, lw=0.5))
        y -= LH
    return y

HEADS = ["(A) Pleural effusion", "(B) " + rows[1]["p"], "(C) Failure case: edema"]
ML, MR, GAP = 0.05, 0.05, 0.14
COL1 = 0.28 * FW; RH = FH / 3
labw = max(wwidth(l, "bold") for l in ("Reference:", "Baseline:", "PARE:", "Template:")) + 0.08
tx0 = ML + COL1 + GAP - 0.05; tw = FW - MR - tx0 - labw
trimmed = []
for n, r in enumerate(rows):
    top = FH - n * RH
    if n: fig.add_artist(Line2D([ML / FW, (FW - MR) / FW], [top / FH, top / FH], color="#d1d5db", lw=0.5))
    fig.text(ML / FW, (top - 0.08 - PT / 72) / FH, HEADS[n], fontsize=PT, weight="bold", va="baseline")
    side = min(COL1 - 0.02, RH - 0.42)
    ax = fig.add_axes([ML / FW, (top - 0.24 - side) / FH, side / FW, side / FH])
    im = Image.open(te[r["i"]]["image_paths"][0]).convert("L"); w0, h0 = im.size; s0 = min(w0, h0)
    im = im.crop(((w0 - s0) // 2, (h0 - s0) // 2, (w0 - s0) // 2 + s0, (h0 - s0) // 2 + s0))
    ax.imshow(np.asarray(im), cmap="gray", interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#d1d5db"); sp.set_linewidth(0.5)
    y = top - 0.24 - PT / 72
    items = [("Reference:", None if r["fail"] else r["ref"], "[not reported]", "black", True),
             ("Baseline:", None, r["base_tag"], "black", False),
             ("PARE:", r["pare"], None, GREEN, True),
             ("Template:", TEMPLATES[r["p"]], None, ORANGE, False)]
    for lab, sent, tag, col, bm in items:
        fig.text(tx0 / FW, y / FH, lab, fontsize=PT, weight="bold", va="baseline")
        if sent is None:
            y = draw([[(0.0, (tag, "normal", "italic", False))]], tx0 + labw, y, GRAY)
        else:
            tk, cut = fit2(sent, tw, r["match"], bm)
            if cut: trimmed.append(f"row {'ABC'[n]} {lab.rstrip(':')}")
            y = draw(layout(tk, tw), tx0 + labw, y, col)
    note = (f"probe score {r['score']:.2f} · not confirmed by reference" if r["fail"] else
            f"probe score {r['score']:.2f} · side {TICK if r['side_ok'] else CROSS} · size {TICK if r['size_ok'] else CROSS}")
    fig.text(tx0 / FW, (y - 0.03) / FH, note, fontsize=PT, color=GRAY, va="baseline")
    assert y - 0.03 > top - RH, "text panel overflows its row"
out = f"{W}/figures/fig_examples"
fig.savefig(out + ".pdf", facecolor="white"); fig.savefig(out + ".png", dpi=300, facecolor="white"); plt.close(fig)
print(f"font: STIXGeneral (Times-like), tick/cross glyphs {'present' if tick_ok else 'missing -> yes/no used'}")
print(f"saved midl_work/figures/fig_examples.pdf (vector) and .png; size {FW} x {FH} in")
print("trimmed: " + (", ".join(trimmed) if trimmed else "none"))
