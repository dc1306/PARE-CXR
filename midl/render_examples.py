"""Render the qualitative-examples figure of the PARE paper.

Input : a JSON file with a list of rows (see EXAMPLE_ROWS below for the fields).
Output: <out>.pdf (vector, fonts embedded) and <out>.png (preview).
Usage : python render_examples.py rows.json out_basename

The script never prints any text, ID or image content; it only reports
whether it saved the files and whether any sentence had to be shortened.
"""
import json, sys, textwrap
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
from PIL import Image

# ---------- style ----------
for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower() or "nimbusroman" in f.lower().replace(" ", ""):
        fm.fontManager.addfont(f)
_fams = {f.name for f in fm.fontManager.ttflist}
FONT = next((n for n in ("TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Serif") if n in _fams), "serif")
mpl.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "ps.fonttype": 42})

INK, MUTE, RULE = "#1b1f24", "#6b7280", "#d0d5dc"
CARD = "#f5f7fa"
GREEN, ORANGE, RED, BLUE = "#15803d", "#c2410c", "#b91c1c", "#1d4ed8"
FS, FS_LAB, FS_HEAD, FS_FOOT = 7.6, 7.0, 8.4, 6.6

W_IN = 6.3              # full text width of the MIDL template
ROW_H_IN = 1.5         # height of one row
GAP_IN = 0.10
IMG_FRAC = 0.235        # share of the width used by the X-ray
LAB_W = 0.105           # label column inside the text panel (axes fraction)
WRAP = 78               # characters per line in the text column
MAXLINES = 2


def wrap(s, n=WRAP, maxl=MAXLINES):
    lines = textwrap.wrap(s, n)
    trimmed = len(lines) > maxl
    if trimmed:
        lines = lines[:maxl]
        lines[-1] = lines[-1].rstrip(" ,;.") + " …"
    return lines, trimmed


def draw_runs(ax, x, y, text, highlights, color, fs, weight="normal", style="normal"):
    """Draw one line, bolding (and underlining) the highlighted words."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    words = text.split(" ")
    inv = ax.transAxes.inverted()
    for i, wd in enumerate(words):
        core = wd.strip(".,;:…").lower()
        hl = core in highlights
        t = ax.text(x, y, wd + (" " if i < len(words) - 1 else ""), transform=ax.transAxes,
                    fontsize=fs, color=color, va="baseline", ha="left",
                    fontweight="bold" if (hl or weight == "bold") else "normal", fontstyle=style)
        bb = t.get_window_extent(renderer=r)
        (x0, y0), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if hl:
            probe = ax.text(0, 0, wd.rstrip(".,;:"), fontsize=fs, fontweight="bold",
                            transform=ax.transAxes)
            wbb = probe.get_window_extent(renderer=r)
            probe.remove()  # measuring only; must not stay in the figure or its text layer
            wlen = (inv.transform((wbb.x1, 0))[0] - inv.transform((wbb.x0, 0))[0])
            ax.plot([x, x + wlen], [y - 0.022, y - 0.022], color=color, lw=0.6,
                    transform=ax.transAxes, solid_capstyle="butt")
        x = x1
    return x


def render(rows, out):
    n = len(rows)
    H = n * ROW_H_IN + (n - 1) * GAP_IN
    fig = plt.figure(figsize=(W_IN, H))
    any_trim = False
    for k, row in enumerate(rows):
        top = 1 - k * (ROW_H_IN + GAP_IN) / H
        h = ROW_H_IN / H
        failure = row.get("kind") == "failure"
        accent = RED if failure else BLUE

        # card background
        card = fig.add_axes([0, top - h, 1, h]); card.set_axis_off()
        card.add_patch(FancyBboxPatch((0.003, 0.02), 0.994, 0.96, boxstyle="round,pad=0,rounding_size=0.012",
                                      fc=CARD, ec=RULE, lw=0.6, transform=card.transAxes, mutation_aspect=W_IN / ROW_H_IN))

        # image
        pad = 0.07 * h
        iw = IMG_FRAC * 0.93
        ih_in = ROW_H_IN * 0.86
        iw = min(iw, ih_in / W_IN)
        axi = fig.add_axes([0.012, top - h + pad, iw, h - 2 * pad])
        img = Image.open(row["image"]).convert("L")
        s = min(img.size); l = (img.size[0] - s) // 2; t = (img.size[1] - s) // 2
        axi.imshow(img.crop((l, t, l + s, t + s)), cmap="gray", aspect="auto", interpolation="lanczos")
        axi.set_xticks([]); axi.set_yticks([])
        for sp in axi.spines.values(): sp.set_color(RULE); sp.set_linewidth(0.6)

        # text panel
        x0 = 0.012 + iw + 0.022
        axt = fig.add_axes([x0, top - h + pad * 0.6, 0.985 - x0, h - 1.2 * pad]); axt.set_axis_off()
        axt.set_xlim(0, 1); axt.set_ylim(0, 1)

        # header: letter badge + title
        axt.text(0, 0.95, f" {row['label']} ", transform=axt.transAxes, fontsize=FS_HEAD, fontweight="bold",
                 color="white", va="top", ha="left",
                 bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", fc=accent, ec="none"))
        axt.text(0.065, 0.95, row["title"], transform=axt.transAxes, fontsize=FS_HEAD, fontweight="bold",
                 color=INK, va="top", ha="left")

        hl = {w.lower() for w in row.get("highlight", [])}
        lines = [("Reference", row["reference"], INK, "normal"),
                 ("Baseline", row["baseline"], MUTE, "italic"),
                 ("PARE", row["pare"], GREEN, "normal"),
                 ("Template", row["template"], ORANGE, "normal")]
        y = 0.73
        dy = 0.115
        for lab, txt, col, sty in lines:
            if txt.startswith("["):
                col, sty = MUTE, "italic"
            axt.text(0, y, lab, transform=axt.transAxes, fontsize=FS_LAB, fontweight="bold",
                     color=MUTE if lab == "Baseline" else col if lab in ("PARE", "Template") else INK,
                     va="baseline", ha="left")
            ws, tr = wrap(txt); any_trim |= tr
            for j, ln in enumerate(ws):
                draw_runs(axt, LAB_W, y, ln,
                          hl if lab in ("Reference", "PARE") else set(), col, FS, style=sty)
                y -= dy
            y -= 0.035
        # footer
        axt.plot([0, 1], [0.075, 0.075], color=RULE, lw=0.5, transform=axt.transAxes)
        axt.text(0, 0.0, row["footer"], transform=axt.transAxes, fontsize=FS_FOOT, color=MUTE,
                 va="bottom", ha="left")
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"saved {out}.pdf and .png; size {W_IN:.1f} x {H:.2f} in; shortened: {'yes' if any_trim else 'no'}")


EXAMPLE_ROWS = [  # invented placeholder content, used only to design the layout
    {"label": "A", "title": "Pleural effusion, recovered", "kind": "success", "image": "placeholder.png",
     "reference": "There is a small right pleural effusion with adjacent basilar atelectasis.",
     "baseline": "[pleural effusion not mentioned]",
     "pare": "A small right pleural effusion is present.",
     "template": "There is a pleural effusion.",
     "highlight": ["small", "right"],
     "footer": "probe score 0.93   •   side matches   •   size matches"},
    {"label": "B", "title": "Atelectasis, recovered", "kind": "success", "image": "placeholder.png",
     "reference": "Mild bibasilar atelectasis is seen, slightly worse on the left compared to the prior study.",
     "baseline": "[atelectasis not mentioned]",
     "pare": "There is mild bibasilar atelectasis.",
     "template": "There is atelectasis.",
     "highlight": ["mild", "bibasilar"],
     "footer": "probe score 0.88   •   side matches   •   size matches"},
    {"label": "C", "title": "Failure case: edema", "kind": "failure", "image": "placeholder.png",
     "reference": "[edema not reported]",
     "baseline": "[edema not mentioned]",
     "pare": "There is mild pulmonary vascular congestion and interstitial edema.",
     "template": "There is pulmonary edema.",
     "highlight": [],
     "footer": "probe score 0.98   •   not confirmed by the reference"},
]

if __name__ == "__main__":
    if len(sys.argv) == 3:
        render(json.load(open(sys.argv[1])), sys.argv[2])
    else:
        render(EXAMPLE_ROWS, "mock_examples")
