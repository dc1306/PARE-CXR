"""Figure 2 from the MIDL test outputs (CheXagent-8B, λ = 1.5, merger chosen by PARE_MERGER), with the original rule
(Medical-VLM-Enrichment/experiments/paper_final/fig2_example.py; RULES_extras X4). A valid example satisfies ALL of:
gate fired for k; reference CheXbert-positive for k; baseline blank for k (CheXbert classification); the merger appended
a sentence for k; that sentence has a size/severity/laterality/location descriptor. Preference: the previous paper
example if still valid, else the shortest baseline + reference.
Writes the figure and a text file with the chosen example to midl_work/figures/ (never printed). Prints only counts and
yes/no answers about the previous example (its ID is read from the old script and never printed)."""
import os, sys, re, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, PROJ, REPO, CACHE, MERGER, STEER_5, IDX, clean, load_manifest, findings_idx
import importlib.util
spec = importlib.util.spec_from_file_location("safe_merger", f"{REPO}/pare/safe_merger.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
SPLIT = sm._split_sentences_v2 if MERGER == "v2" else sm._split_sentences
from f1chexbert import F1CheXbert
S = F1CheXbert(device="cuda:0")
def rrg(t):
    t = clean(t).lower() if t else ""
    if not t: return [0] * 14
    raw = S.get_label(t, mode="rrg"); return [int(raw[j]) if j < len(raw) and raw[j] != "" else 0 for j in range(14)]
TEMPLATES = {"Atelectasis": "There is atelectasis.", "Cardiomegaly": "The heart is enlarged.",
             "Consolidation": "There is consolidation.", "Edema": "There is pulmonary edema.",
             "Pleural Effusion": "There is a pleural effusion."}
DESC = re.compile(r"\b(left|right|bilateral|bibasilar|basilar|small|moderate|large|mild|severe|"
                  r"minimal|trace|lower|upper|lobe|retrocardiac|apical)\b", re.I)
from common import _p
_old = _p("PARE_FIG2_PREVIOUS", "")              # optional: the earlier fig2_example.py holding the previous example
PREV = str(int(re.search(r"^PROVISIONAL = (\d+)", open(_old).read(), re.M).group(1))) if _old else None

te = load_manifest("test"); T = json.load(open(f"{CACHE}/8b_test_texts.json")); idx = T["study_index"]
B, M = T["texts"]["baseline"], T["texts"]["pare_merged"]; TM = T["texts"]["probe_template"]
rec = {}
for f in glob.glob(f"{W}/runs/8b_test_pare/shard*of04/records.jsonl"):
    for l in open(f): r = json.loads(l); rec[r["i"]] = r
rows, prev = [], None
for k, i in enumerate(idx):
    s = te[i]; r = rec[i]; sid = str(s["study_id"]).lstrip("s")
    is_prev = sid == PREV
    if not r["fired"] and not is_prev: continue
    b = B[k] or ""; appended = M[k][len(b.rstrip()):].strip() if M[k] != b else ""
    ref = rrg(s.get("section_findings", ""))
    cls = S.get_label(b.strip(), mode="classification") if b.strip() else [""] * 14
    for p in STEER_5:
        fired, refpos, blank = p in r["fired"], ref[IDX[p]] == 1, cls[IDX[p]] == ""
        sent = [x for x in SPLIT(appended) if rrg(x)[IDX[p]] == 1] if appended else []
        valid = fired and refpos and blank and bool(sent) and bool(DESC.search(sent[0]))
        if is_prev and refpos and blank:
            prev = prev or {}
            prev[p] = dict(fired=fired, merged_has=rrg(M[k])[IDX[p]] == 1, template_has=rrg(TM[k])[IDX[p]] == 1,
                           baseline_has=rrg(b)[IDX[p]] == 1, valid=valid)
        if valid:
            rows.append(dict(i=i, sid=sid, p=p, baseline=clean(b), pare=sent[0], template=TEMPLATES[p],
                             reference=clean(s.get("section_findings", "")), image=s["image_paths"][0], prev=is_prev))
rows.sort(key=lambda x: (not x["prev"], len(x["baseline"]) + len(x["reference"])))
print(f"merger {MERGER}: {len(rows)} valid candidates for Figure 2; previous example in the test set with findings: "
      f"{any(str(te[i]['study_id']).lstrip('s') == PREV for i in idx)}")
if prev:
    for p, d in prev.items():
        print(f"previous example, {p} (reference positive, baseline blank): gate fired {d['fired']}; baseline includes it "
              f"{d['baseline_has']}; PARE merged includes it {d['merged_has']}; probe+template includes it "
              f"{d['template_has']}; still a valid Figure 2 example {d['valid']}")
else:
    print("previous example: no steered pathology with reference positive and baseline blank (or not in the test set)")
if rows:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, textwrap
    from PIL import Image
    c = rows[0]; os.makedirs(f"{W}/figures", exist_ok=True)
    fig = plt.figure(figsize=(12, 5)); ax = fig.add_axes([0.01, 0.05, 0.3, 0.9]); ax.imshow(Image.open(c["image"]).convert("L"), cmap="gray"); ax.axis("off")
    y = 0.95
    for title, txt, col in (("Baseline (CheXagent-8B)", c["baseline"], "black"), (f"PARE appends ({c['p']})", c["pare"], "tab:blue"),
                            ("Probe + template appends", c["template"], "tab:gray"), ("Reference findings", c["reference"], "black")):
        fig.text(0.34, y, title, fontsize=11, weight="bold", color=col, va="top")
        w = textwrap.fill(txt, 95); fig.text(0.34, y - 0.05, w, fontsize=9, va="top", color=col)
        y -= 0.07 + 0.035 * (w.count("\n") + 1)
    fig.savefig(f"{W}/figures/fig2_{MERGER}.png", dpi=200); fig.savefig(f"{W}/figures/fig2_{MERGER}.pdf")
    json.dump({k: v for k, v in c.items() if k != "i"}, open(f"{W}/figures/fig2_{MERGER}_example.json", "w"), indent=1)
    print(f"figure written to midl_work/figures/fig2_{MERGER}.png/.pdf (pathology {c['p']}; previous example reused: {c['prev']}; "
          f"overflow check: text bottom at {y:.2f})")
