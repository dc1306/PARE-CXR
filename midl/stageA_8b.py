"""Stage A driver for one shard: 8B val features (no generation) -> train (generation) -> test (generation).
Each step is a separate guarded process (environment check each time); every step is resumable."""
import sys, os, subprocess
k, n = int(sys.argv[1]), int(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import TOOLS; guard = f"{TOOLS}/run_guarded.py"
for split, gen in (("val", 0), ("train", 1), ("test", 1)):
    r = subprocess.run([sys.executable, guard, f"{here}/gen_features_8b.py", "--split", split, "--shard", str(k),
                        "--nshards", str(n), "--generate", str(gen)])
    if r.returncode != 0:
        sys.exit(f"step {split} failed with code {r.returncode}")
print("STAGE A SHARD DONE", k, n)
