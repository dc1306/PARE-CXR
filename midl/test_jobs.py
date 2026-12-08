"""The test-set generation jobs (RULES R8): one steer.py command per model, condition and shard.
Run them in any order (each shard resumes from its checkpoint). Also used by audit_conditions.py.
Usage: python test_jobs.py   (prints the commands)"""
import os

M = os.path.dirname(os.path.abspath(__file__))
CONDS = ["pare", "mean", "random", "nogate", "othermap", "prompt"]
NSH = 4


def build_jobs():
    """(name, model, script, args) for every test shard, in priority order."""
    jobs = []
    for cond in CONDS + ["pare_alltoken"]:
        for model in ("8b", "3b"):
            if cond == "pare_alltoken" and model == "3b": continue
            c, extra = (("pare", ["--probe", "alltoken"]) if cond == "pare_alltoken" else (cond, []))
            for k in range(NSH):
                jobs.append((f"{model}_test_{cond}_s{k}", model, f"{M}/steer.py",
                             ["--model", model, "--split", "test", "--cond", c, "--shard", str(k), "--nshards", str(NSH)] + extra))
    return jobs


if __name__ == "__main__":
    for name, model, script, args in build_jobs():
        print(f"[{model}] python {os.path.relpath(script)} {' '.join(args)}")
