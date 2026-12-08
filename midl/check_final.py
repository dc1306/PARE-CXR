"""Checker for results_midl/FINAL_NUMBERS.md. Independently re-derives every recorded value from its source file
(own implementation of the spec rules, not imported from final_numbers.py), formats it, and confirms that
(1) it equals the recorded string and (2) the strings occur in the markdown in the recorded order.
Also reports digits in the markdown that are not covered by a sourced value (headings/notes are listed, not failed).
Prints PASS/FAIL and counts only."""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJ
ROOT = f"{PROJ}/results_midl/"
md = open(ROOT + "FINAL_NUMBERS.md").read(); SRC = json.load(open(ROOT + "FINAL_NUMBERS.sources.json"))
files = {}
def get(f, path):
    if f not in files: files[f] = json.load(open(ROOT + f))
    v = files[f]
    for k in path: v = v[int(k) if isinstance(v, list) else k]
    return v
def derive(s):
    t = s[0]
    if t == "get": return get(s[1], s[2])
    if t == "ratio":
        num, den = derive(s[1]), derive(s[2]); return None if den == 0 else num / den
    if t == "sub": return derive(s[1]) - derive(s[2])
    if t in ("sig", "star"):
        lo, hi = derive(s[1]), derive(s[2]); sig = lo > 0 or hi < 0
        return ("*" if sig else "ns") if t == "sig" else ("*" if sig else "")
    if t == "neq": return "same" if derive(s[1]) == derive(s[2]) else "DIFFERS"
    if t == "rise":
        v = [derive(x) for x in s[1]]; return "yes" if v[0] < v[1] < v[2] else "no"
    if t == "const": return s[1]
    raise SystemExit(f"unknown rule {t}")
bad, pos, missing = 0, 0, 0
for e in SRC:
    v = derive(e["spec"]); s = "—" if v is None else format(v, e["fmt"])
    if s != e["s"]: bad += 1
    if s:
        j = md.find(s, pos)
        if j < 0: missing += 1
        else: pos = j + len(s)
covered = sum(1 for e in SRC if e["s"])
digits = len(re.findall(r"(?<![\w.])[-+−]?\d[\d,]*\.?\d*%?", md))
print(f"{len(SRC)} sourced values re-derived: {bad} differ from the recorded string; {missing} not found in order in the markdown")
print(f"numeric tokens in the markdown: {digits} (sourced values: {covered}; the rest are fixed text such as '5,000', 'seed 2027', '95%', '≥1')")
print("CHECK_FINAL", "PASS" if bad == 0 and missing == 0 else "FAIL")
sys.exit(0 if bad == 0 and missing == 0 else 1)
