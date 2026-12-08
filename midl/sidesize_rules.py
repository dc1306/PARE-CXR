"""Rule-based side (laterality) and size/severity parser (RULES_extras X3), shared by side_size.py, diag_merger.py and
the figure scripts. parse(text, pathology) -> (positive mention, frozenset of sides, size or None)."""
import re

KEY = {"Atelectasis": r"atelecta", "Cardiomegaly": r"cardiomegaly|heart (?:size )?(?:is |appears )?(?:mildly |moderately |severely )?enlarged|enlarged (?:cardiac|heart)|cardiac (?:silhouette|size) (?:is )?(?:mildly |moderately |severely )?enlarged",
       "Consolidation": r"consolidat", "Edema": r"edema", "Pleural Effusion": r"effusion"}
NEG = r"\b(?:no|without|free of|negative for|resolved|resolution of|clear of|not)\b"
SIZE = [("small", r"\b(?:trace|small|tiny|minimal|mild|minimally|mildly)\b"), ("moderate", r"\b(?:moderate|moderately)\b"),
        ("large", r"\b(?:large|severe|severely|extensive|massive)\b")]
RANK = {"small": 0, "moderate": 1, "large": 2}

def parse(text, p):
    side, size, pos = set(), None, False
    for s in re.split(r"[.;\n]", (text or "").lower()):
        m = re.search(KEY[p], s)
        if not m or re.search(NEG, s[:m.start()]): continue
        pos = True
        if re.search(r"\b(?:bilateral|both|bibasilar|bibasal)\b", s): side |= {"left", "right"}
        if re.search(r"\bleft\b", s): side.add("left")
        if re.search(r"\bright\b", s): side.add("right")
        for name, rx in SIZE:
            if re.search(rx, s) and (size is None or RANK[name] > RANK[size]): size = name
    return pos, frozenset(side), size

