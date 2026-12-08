"""Runs a script after the environment check (envguard.py). Usage: python run_guarded.py <script.py> [args...]

flash_attn is hidden (sys.modules entry None), so transformers uses its standard attention, as in all paper runs."""
import sys, os, runpy
sys.modules["flash_attn"] = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envguard
envguard.check()
script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
