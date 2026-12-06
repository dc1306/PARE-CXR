"""Final checker (audit item 12): re-reads every number in every LaTeX table and compares it with the value re-derived
from the result JSON files. Also fails if a table has a digit outside \\val{} in its data rows (an unchecked number).
usage: check_tables.py [--dir results_midl/tables]; exit 1 on any mismatch. Prints counts only."""
import os, re, sys, json, glob, argparse
PROJ = "/mnt/raid/obed/Medical_MoE_Project"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=f"{PROJ}/results_midl/tables"); a = ap.parse_args()
EV = f"{PROJ}/results_midl/eval"
FMT = {"f3": "{:.3f}", "s3": "{:+.3f}", "pct1": None, "int": None, "f2": "{:.2f}"}
def fmt(v, f):
    if f == "pct1": return f"{100 * v:.1f}"
    if f == "int": return f"{int(v)}"
    return FMT[f].format(v)
bad, total, files = 0, 0, sorted(glob.glob(f"{a.dir}/*.tex"))
assert files, "no tables"
cache = {}
for tex in files:
    body = open(tex).read()
    src = json.load(open(tex[:-4] + ".sources.json"))
    data = body.split("\\midrule", 1)[1].split("\\bottomrule")[0]
    vals = re.findall(r"\\val\{([^}]*)\}", data)                # numbers in the data rows only
    if re.findall(r"\\val\{[^}]+\}", body.split("\\midrule", 1)[0]):
        print(f"{os.path.basename(tex)}: numbers in the header"); bad += 1
    stray = re.findall(r"\d", re.sub(r"\\val\{[^}]*\}", "", data).replace("CheXagent-8B", "").replace("CheXagent-2-3B", "")
                       .replace("Steer-5", "").replace("(8B)", ""))
    n_bad = 0
    if len(vals) != len(src):
        print(f"{os.path.basename(tex)}: {len(vals)} numbers but {len(src)} sources"); n_bad += 1
    for v, s in zip(vals, src):
        if s["file"] not in cache: cache[s["file"]] = json.load(open(f"{EV}/{s['file']}"))
        d = cache[s["file"]]
        for k in s["path"]: d = d[k]
        n_bad += fmt(d, s["fmt"]) != v
    if stray:
        print(f"{os.path.basename(tex)}: {len(stray)} digits outside \\val in data rows"); n_bad += 1
    total += len(vals); bad += n_bad
    print(f"{os.path.basename(tex)}: {len(vals)} numbers checked, {n_bad} problems")
print(f"CHECK_TABLES {'PASS' if bad == 0 else 'FAIL'}: {total} numbers in {len(files)} tables, {bad} problems")
sys.exit(1 if bad else 0)
