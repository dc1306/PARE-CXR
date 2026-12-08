"""Environment lock and guard.

python envguard.py --lock <name>   : record every visible package (name, version, source) to $PARE_MIDL_WORK/env_lock_<name>.json
import envguard; envguard.check()  : called at the start of every run (run_guarded.py); stops if anything changed.

The lock name is the conda environment's name: chexagent_env (8B) or chexagent3b (3B); the pipeline scripts record
the digest of these two locks. PARE_ENVGUARD_IGNORE (comma-separated) lists package names to leave out of the check.
"""
import sys, os, json, hashlib, importlib.metadata as md
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W as LOCKDIR
KEY = ["torch", "transformers", "tokenizers", "scikit-learn", "numpy", "scipy", "pandas", "threadpoolctl",
       "f1chexbert", "huggingface-hub", "accelerate", "pillow", "einops", "timm", "sentencepiece", "safetensors",
       "appdirs", "radgraph"]


def _env_name():
    p = sys.executable
    return "chexagent3b" if "chexagent3b" in p else ("chexagent_env" if "chexagent_env" in p else "midl_" + os.path.basename(os.path.dirname(os.path.dirname(p))))


IGNORE = {x.strip().lower() for x in os.environ.get("PARE_ENVGUARD_IGNORE", "").split(",") if x.strip()}


def snapshot():
    """First-found distribution per name, in sys.path order (= what Python imports)."""
    seen = {}
    for d in md.distributions():
        name = (d.metadata["Name"] or "").lower().replace("_", "-")
        if name in IGNORE: continue
        if name and name not in seen:
            loc = str(d.locate_file(""))
            src = "~/.local" if "/.local/" in loc else ("env" if "/envs/" in loc else loc)
            seen[name] = (d.version, src)
    return dict(sorted(seen.items()))


def _digest(snap):
    return hashlib.md5(json.dumps(snap, sort_keys=True).encode()).hexdigest()


def check(name=None):
    name = name or _env_name()
    lock = json.load(open(f"{LOCKDIR}/env_lock_{name}.json"))
    snap = {k: list(v) for k, v in snapshot().items()}
    if lock["python"] != sys.version.split()[0] or _digest(snap) != lock["digest"]:
        diff = [k for k in set(snap) | set(lock["packages"]) if snap.get(k) != lock["packages"].get(k)]
        raise SystemExit(f"ENVGUARD STOP: environment '{name}' changed since lock: {sorted(diff)[:20]}")
    print(f"[envguard] {name}: python {lock['python']}, {len(snap)} packages, digest {lock['digest'][:10]} OK", flush=True)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--lock":
    name = sys.argv[2]
    snap = {k: list(v) for k, v in snapshot().items()}
    lock = dict(python=sys.version.split()[0], executable=sys.executable, pythonpath=os.environ.get("PYTHONPATH"),
                packages=snap, digest=_digest(snap))
    json.dump(lock, open(f"{LOCKDIR}/env_lock_{name}.json", "w"), indent=1)
    n_local = sum(1 for v in snap.values() if v[1] == "~/.local")
    print(f"locked {name}: python {lock['python']}, {len(snap)} packages ({n_local} from ~/.local), digest {lock['digest'][:10]}")
    for k in KEY:
        if k in snap:
            print(f"  {k:16s} {snap[k][0]:14s} {snap[k][1]}")
        else:
            print(f"  {k:16s} (not installed)")
