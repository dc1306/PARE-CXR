"""Final checker (audit item 12): re-reads every number in every LaTeX table and compares it with the value re-derived
from the result JSON files. Fails if: a number differs; a table has a digit outside \\val{} in its data rows (an
unchecked number); a number sits in a row whose labels do not name the model / condition its source path points to
(this checker keeps its own label map); the evaluation files are not final (test split, n = 2,255, not partial,
frozen RULES hash) unless --dryrun. usage: check_tables.py [--dir DIR] [--dryrun 0]; exit 1 on any problem."""
import os, re, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import PROJ, W
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=f"{PROJ}/results_midl/tables")
ap.add_argument("--dryrun", type=int, default=0); a = ap.parse_args()
EV = f"{PROJ}/results_midl/eval"
MODEL_LABEL = {"8b": "CheXagent-8B", "3b": "CheXagent-2-3B"}            # independent copy of the row labels
KEY_LABEL = {"baseline": "Baseline", "pare_raw": "PARE (raw)", "pare_merged": "PARE (merged)",
             "probe_template": "Probe + template", "mean_merged": "Mean shift", "random_merged": "Random shift",
             "nogate_merged": "No gate", "othermap_merged": "Other pathology's map",
             "prompt_merged": "Probe-gated prompting", "pare_alltoken_merged": "PARE, all-token probe (8B)"}
def fmt(v, f):
    if f == "pct1": return f"{100 * v:.1f}"
    if f == "int": return f"{int(v)}"
    return {"f3": "{:.3f}", "s3": "{:+.3f}", "f2": "{:.2f}"}[f].format(v)
def row_key(path):
    if path[0] == "metrics": return path[1]
    if path[0] == "bootstrap": return path[2].split("-vs-")[0]
    if path[0] == "conditions": return path[1]
    raise ValueError(path)
bad, total, files = 0, 0, sorted(glob.glob(f"{a.dir}/*.tex"))
assert files, "no tables"
cache = {}
frozen = open(f"{W}/RULES.sha256").read().split()[0] if os.path.exists(f"{W}/RULES.sha256") else None
for tex in files:
    body = open(tex).read()
    src = json.load(open(tex[:-4] + ".sources.json"))
    data = body.split("\\midrule", 1)[1].split("\\bottomrule")[0]
    rows = [r for r in data.split("\\\\") if r.strip()]
    vals = [(ri, v) for ri, r in enumerate(rows) for v in re.findall(r"\\val\{([^}]*)\}", r)]
    n_bad = 0
    if re.findall(r"\\val\{[^}]+\}", body.split("\\midrule", 1)[0]):
        print(f"{os.path.basename(tex)}: numbers in the header"); n_bad += 1
    stray = re.findall(r"\d", re.sub(r"\\val\{[^}]*\}", "", data).replace("CheXagent-8B", "").replace("CheXagent-2-3B", "")
                       .replace("Steer-5", "").replace("(8B)", ""))
    if stray:
        print(f"{os.path.basename(tex)}: {len(stray)} digits outside \\val in data rows"); n_bad += 1
    if len(vals) != len(src):
        print(f"{os.path.basename(tex)}: {len(vals)} numbers but {len(src)} sources"); n_bad += 1
    for (ri, v), s in zip(vals, src):
        if s["file"] not in cache:
            J = cache[s["file"]] = json.load(open(f"{EV}/{s['file']}"))
            if not a.dryrun:
                ok = J["split"] == "test" and J["n"] == 2255 and not J["partial"] and J["rules_sha256"] == frozen
                if not ok: print(f"{s['file']}: not a final test evaluation"); n_bad += 1
        d = cache[s["file"]]
        for k in s["path"]: d = d[k]
        n_bad += fmt(d, s["fmt"]) != v
        model = s["file"].split("_")[0]; key = row_key(s["path"]); rtext = rows[ri].replace("\\_", "_")
        labs = [KEY_LABEL.get(key, key)] + ([KEY_LABEL[key + "_merged"]] if s["path"][0] == "conditions" and key + "_merged" in KEY_LABEL else [])
        if ri != s["row"] or MODEL_LABEL[model] not in rtext or not any(l in rtext for l in labs):
            n_bad += 1
            print(f"{os.path.basename(tex)} row {ri}: number's source ({model}, {key}) does not match the row labels")
    total += len(vals); bad += n_bad
    print(f"{os.path.basename(tex)}: {len(vals)} numbers checked, {n_bad} problems")
print(f"CHECK_TABLES {'PASS' if bad == 0 else 'FAIL'}: {total} numbers in {len(files)} tables, {bad} problems")
sys.exit(1 if bad else 0)
