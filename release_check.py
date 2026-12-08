"""Pre-release scan of the files git would publish (tracked + untracked-but-not-ignored).
Fails if any file is a data/output type, is large, or contains MIMIC-style identifiers (subject p1xxxxxxx / study
s5xxxxxxx / 40-hex DICOM ids), absolute machine paths, or names listed in RELEASE_FORBIDDEN (comma-separated, from the
environment, never stored in the repo). Prints file names and counts only, never the matching text."""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                       capture_output=True, text=True, check=True).stdout.split()
DATA_EXT = (".json", ".jsonl", ".npy", ".npz", ".pkl", ".pt", ".pth", ".bin", ".safetensors", ".csv", ".tsv", ".jpg",
            ".jpeg", ".png", ".dcm", ".pdf", ".log", ".gz", ".zip", ".tar", ".h5")
PAT = {"subject id": re.compile(r"\bp1\d{7}\b"), "study id": re.compile(r"\bs5\d{7}\b"),
       "dicom id": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}\b"),
       "absolute path": re.compile(r"(/mnt/|/DATA\d|/home/|/Users/|[A-Z]:\\\\)")}
for i, w in enumerate(x.strip() for x in os.environ.get("RELEASE_FORBIDDEN", "").split(",") if x.strip()):
    PAT[f"forbidden word {i + 1}"] = re.compile(re.escape(w), re.I)
problems = []
for f in files:
    p = os.path.join(ROOT, f)
    if f.lower().endswith(DATA_EXT): problems.append((f, "data/output file type")); continue
    if os.path.getsize(p) > 300_000: problems.append((f, "larger than 300 kB")); continue
    try: t = open(p, encoding="utf-8").read()
    except UnicodeDecodeError: problems.append((f, "binary")); continue
    for name, rx in PAT.items():
        if f == "release_check.py" and name == "absolute path": continue   # its own pattern
        n = len(rx.findall(t))
        if n: problems.append((f, f"{n} x {name}"))
print(f"{len(files)} files would be published")
for f, why in problems: print(f"  PROBLEM {f}: {why}")
print("RELEASE_CHECK", "PASS" if not problems else f"FAIL ({len(problems)} problems)")
sys.exit(1 if problems else 0)
