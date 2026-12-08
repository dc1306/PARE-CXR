"""Writes results_midl/FINAL_NUMBERS.md (merger v2, official; old merger v1 side by side), aggregates only.
Every number is produced by V(spec, fmt): spec says which source file / key it comes from (and any ratio, difference or
significance rule); all (string, spec, fmt) are saved to FINAL_NUMBERS.sources.json so check_final.py can re-derive
each one independently and confirm the markdown. Sources: results_midl/eval/*.json and results_midl/diag_merger_*.json
(v2); results_midl/v1_merger_archive/{eval,recomputed/...} (v1)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJ, STEER_5

R2, R1 = "", "v1_merger_archive/"                           # relative to results_midl
R1R = "v1_merger_archive/recomputed/"
ROOT = f"{PROJ}/results_midl/"
_cache = {}
def load(f):
    if f not in _cache: _cache[f] = json.load(open(ROOT + f))
    return _cache[f]
def ev(s):
    op = s[0]
    if op == "get":
        v = load(s[1])
        for k in s[2]: v = v[k]
        return v
    if op == "ratio": a, b = ev(s[1]), ev(s[2]); return a / b if b else None
    if op == "sub": return ev(s[1]) - ev(s[2])
    if op == "sig": return "*" if (ev(s[1]) > 0 or ev(s[2]) < 0) else "ns"
    if op == "star": return "*" if (ev(s[1]) > 0 or ev(s[2]) < 0) else ""
    if op == "neq": return "DIFFERS" if ev(s[1]) != ev(s[2]) else "same"
    if op == "rise": v = [ev(x) for x in s[1]]; return "yes" if all(b > a for a, b in zip(v, v[1:])) else "no"
    if op == "const": return s[1]
    raise ValueError(op)
SRC = []
def V(spec, fmt=".3f"):
    v = ev(spec); s = "—" if v is None else format(v, fmt)
    SRC.append(dict(s=s, spec=spec, fmt=fmt)); return s
G = lambda f, *p: ("get", f, list(p))

NAMES = [("baseline", "Baseline"), ("pare_raw", "Raw PARE"), ("pare_merged", "PARE"), ("nogate_merged", "Without gate"),
         ("mean_merged", "Mean shift"), ("random_merged", "Random displacement"), ("othermap_merged", "Other pathology's map"),
         ("pare_alltoken_merged", "8B all-token probe"), ("prompt_merged", "Prompting"), ("probe_template", "Probe + template")]
MET = [("macro_5", "Steer-5"), ("macro_13", "All-13"), ("micro_14", "Micro-14"), ("rg", "RadGraph-F1 (partial)")]

def files(m, base):
    rr = R1R if base == R1 else R2
    return dict(S=f"{base}eval/{m}_test_SUPP.json", X=f"{rr}eval/summary_extras.json", RG=f"{rr}eval/radgraph_{m}_test.json",
                RP=f"{rr}eval/radgraph_patient_ci.json", P=f"{rr}eval/supp_precision.json", GR=f"{rr}eval/gate_rates.json",
                D=f"{rr}diag_merger_{m}.json" if base == R2 else f"{rr}merger_fix/diag_merger_{m}.json", SS=f"{rr}eval/side_size.json")

def val(F, m, k, x):
    return G(F["RG"], "mean", k, 1) if x == "rg" else G(F["S"], "metrics", k, x)
def cmp(F, m, k, ref, x):
    """(delta, study lo, study hi, patient lo, patient hi) specs."""
    pair = f"{k}-vs-{ref}"
    if x == "rg":
        return (G(F["RG"], "ci", pair, "delta", 1), G(F["RG"], "ci", pair, "lo", 1), G(F["RG"], "ci", pair, "hi", 1),
                G(F["RP"], m, pair, "lo"), G(F["RP"], m, pair, "hi"))
    return (G(F["S"], "bootstrap", "results", pair, x, "delta"), G(F["S"], "bootstrap", "results", pair, x, "lo"),
            G(F["S"], "bootstrap", "results", pair, x, "hi"), G(F["X"], m, "patient_ci", pair, x, "lo"), G(F["X"], m, "patient_ci", pair, x, "hi"))
def cell(F, m, k, ref, x, fd):
    d, lo, hi, plo, phi = cmp(F, m, k, ref, x)
    ss, sp = ("sig", lo, hi), ("sig", plo, phi)
    return (f"{V(d, fd)} [{V(lo, fd)}, {V(hi, fd)}] | {V(ss, 's')} | [{V(plo, fd)}, {V(phi, fd)}] | {V(sp, 's')} | "
            f"{V(('neq', ss, sp), 's')}")

md = ["# FINAL NUMBERS — PARE, MIDL 2027 (merger v2 = official; test set: 2,255 studies with findings, 285 patients)", "",
      "Paired bootstrap, 5,000 resamples, seed 2027: study-level and patient-level (resampling patients). `*` = 95% CI",
      "excludes 0, `ns` = includes 0. `DIFFERS` = the two bootstraps disagree on significance. Every number has a recorded",
      "source (FINAL_NUMBERS.sources.json) and is re-derived by check_final.py.", ""]
for m in ("8b", "3b"):
    F = files(m, R2)
    md += [f"# {m.upper()} (λ = {V(G(F['S'], 'lam'), 'g')})", "", "## a. Table 1", ""]
    for x, xn in MET:
        fd = "+.4f" if x == "rg" else "+.3f"; fv = ".4f" if x == "rg" else ".3f"
        md += [f"### {xn}", "", "| Condition | value | Δ vs baseline [study CI] | study | patient CI | patient | flag | "
               "Δ vs PARE [study CI] | study | patient CI | patient | flag |", "|---" * 12 + "|"]
        for k, n in NAMES:
            if k not in load(F["S"])["metrics"]: continue
            v0 = V(val(F, m, k, x), fv)
            cb = "— | | | | " if k == "baseline" else cell(F, m, k, "baseline", x, fd)
            cp = "— | | | | " if k == "pare_merged" else cell(F, m, k, "pare_merged", x, fd)
            md.append(f"| {n} | {v0} | {cb} | {cp} |")
        md.append("")
    md += ["## b. Per-pathology F1", "", "| Pathology | Baseline | PARE | Mean shift | Prompting | Probe + template |", "|---|---|---|---|---|---|"]
    for p in STEER_5:
        md.append(f"| {p} | " + " | ".join(V(G(F["S"], "metrics", k, "per_label", p, "f1")) for k in
                                         ("baseline", "pare_merged", "mean_merged", "prompt_merged", "probe_template")) + " |")
    md += ["", "## c. Added findings (labels turned positive vs the baseline report): added / confirmed / rate", "",
           "| Method | " + " | ".join(STEER_5) + " | all Steer-5 |", "|---" * 7 + "|"]
    for k, n in (("pare_merged", "PARE"), ("mean_merged", "Mean shift"), ("prompt_merged", "Prompting"), ("probe_template", "Probe + template")):
        pp = lambda p: G(F["S"], "additions_vs_baseline", k, "per_pathology", p, "n_added")
        pc = lambda p: G(F["S"], "additions_vs_baseline", k, "per_pathology", p, "n_confirmed")
        a5, c5 = G(F["S"], "additions_vs_baseline", k, "steer5", "n_added"), G(F["S"], "additions_vs_baseline", k, "steer5", "n_confirmed")
        md.append(f"| {n} | " + " | ".join(f"{V(pp(p), 'd')} / {V(pc(p), 'd')} / {V(('ratio', pc(p), pp(p)))}" for p in STEER_5) +
                  f" | {V(a5, 'd')} / {V(c5, 'd')} / {V(('ratio', c5, a5))} |")
    bn = lambda p: G(F["P"], m, "baseline_precision", p, "n"); bc = lambda p: G(F["P"], m, "baseline_precision", p, "confirmed")
    md += ["| *Baseline's own positive labels* | " + " | ".join(f"{V(bn(p), 'd')} / {V(bc(p), 'd')} / {V(('ratio', bc(p), bn(p)))}" for p in STEER_5) +
           f" | {V(bn('ALL'), 'd')} / {V(bc('ALL'), 'd')} / {V(('ratio', bc('ALL'), bn('ALL')))} |", ""]
    tt = lambda j, f: G(F["P"], m, "tertiles_pooled", j, f)
    md += ["## d. PARE additions by probe-confidence tertile (fired pathologies)", "",
           "| | low | middle | high |", "|---|---|---|---|",
           "| pooled: confirmed rate (n) | " + " | ".join(f"{V(('ratio', tt(j, 'confirmed'), tt(j, 'n')))} ({V(tt(j, 'n'), 'd')})" for j in range(3)) + " |"]
    for p in STEER_5:
        t = lambda j, f: G(F["P"], m, "tertiles_by_pathology", p, j, f)
        rates = [("ratio", t(j, "confirmed"), t(j, "n")) for j in range(3)]
        md.append(f"| {p}: rate (n) | " + " | ".join(f"{V(rates[j])} ({V(t(j, 'n'), 'd')})" for j in range(3)) + f" | rises: {V(('rise', rates), 's')}")
    TT = lambda f: G(F["X"], m, "top_tertile", f)
    md += ["", f"Top tertile (probe ≥ {V(TT('cut'), '.2f')}): confirmed {V(TT('top_rate'))} (n {V(TT('top_n'), 'd')}) vs baseline "
               f"{V(TT('baseline_rate'))}; difference {V(TT('diff'), '+.3f')}, study CI [{V(G(F['X'], m, 'top_tertile', 'study_ci', 0), '+.3f')}, "
               f"{V(G(F['X'], m, 'top_tertile', 'study_ci', 1), '+.3f')}], patient CI [{V(G(F['X'], m, 'top_tertile', 'patient_ci', 0), '+.3f')}, "
               f"{V(G(F['X'], m, 'top_tertile', 'patient_ci', 1), '+.3f')}] (descriptive; tertile cut set on test).", ""]
    md += ["## e. Side / size", "",
           "PARE: added sentences (v2 merger). Baseline: its positive mentions in studies where the reference is also positive.",
           "Probe + template: fixed sentences state no side or size (0% by construction). Agreement = same side (size) as the",
           "reference, among cases where both state one.", "",
           "| Pathology | PARE: states side | side agrees (n) | states size | size agrees (n) | Baseline: states side | side agrees (n) | states size | size agrees (n) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in STEER_5:
        d = lambda f: G(F["D"], "conditions", "pare", p, f)
        s = lambda f: G(F["SS"], m, "baseline", p, f)
        md.append(f"| {p} | {V(d('side_stated'), '.1%')} | {V(d('side_agree'), '.3f')} ({V(d('side_both_stated'), 'd')}) | "
                  f"{V(d('size_stated'), '.1%')} | {V(d('size_agree'), '.3f')} ({V(d('size_both_stated'), 'd')}) | "
                  f"{V(('ratio', s('side_stated'), s('both_positive')), '.1%')} | {V(('ratio', s('side_agree'), s('side_both')))} ({V(s('side_both'), 'd')}) | "
                  f"{V(('ratio', s('size_stated'), s('both_positive')), '.1%')} | {V(('ratio', s('size_agree'), s('size_both')))} ({V(s('size_both'), 'd')}) |")
    md += ["", "## f. Probe and gate", "", "| Pathology | test AUROC | baseline FNs flagged | gate on reference-negatives | gate rate val | gate rate test |",
           "|---|---|---|---|---|---|"]
    for p in STEER_5:
        q = lambda f: G(F["X"], m, "probe", p, f)
        md.append(f"| {p} | {V(q('auroc'))} | {V(q('fn_flagged'), 'd')}/{V(q('baseline_fn'), 'd')} ({V(('ratio', q('fn_flagged'), q('baseline_fn')), '.1%')}) | "
                  f"{V(q('gate_on_ref_neg'), '.1%')} | {V(G(F['GR'], m, 'gate_rate_val', p), '.1%')} | {V(G(F['GR'], m, 'gate_rate_test', p), '.1%')} |")
    md += ["", f"Studies with ≥1 gate fired: validation {V(G(F['GR'], m, 'any_gate_val'), '.1%')}, test {V(G(F['GR'], m, 'any_gate_test'), '.1%')}. "
               f"Mean pathologies flagged per study: validation {V(G(F['GR'], m, 'mean_fired_val'), '.2f')}, test {V(G(F['GR'], m, 'mean_fired_test'), '.2f')}.", ""]
    md += ["## g. Merger diagnostic (v2)", "", "| Condition | appends | exactly one sentence | repeats a baseline sentence | contains a negation |", "|---|---|---|---|---|"]
    for c in ("pare", "mean", "random", "nogate", "othermap", "pare_alltoken", "prompt"):
        if c not in load(F["D"])["conditions"]: continue
        d = lambda f: G(F["D"], "conditions", c, "ALL", f)
        md.append(f"| {c} | {V(d('appends'), 'd')} | {V(d('exactly_one'), '.1%')} | {V(d('repeats_baseline'), '.1%')} | {V(d('negation'), '.1%')} |")
    md.append("")
    # ---------------- h. v1 vs v2 ----------------
    F1 = files(m, R1)
    md += ["## h. Old (merger v1) vs new (merger v2)", "",
           "| Number | v1 | v2 |", "|---|---|---|"]
    for k, n in NAMES:
        if k not in load(F["S"])["metrics"]: continue
        for x, xn in MET:
            fd = "+.4f" if x == "rg" else "+.3f"; parts = []
            for FF in (F1, F):                        # formatted strictly in text order (checker verifies order)
                s = V(val(FF, m, k, x), ".4f" if x == "rg" else ".3f")
                if k != "baseline":
                    d, lo, hi, *_ = cmp(FF, m, k, "baseline", x)
                    s += f" ({V(d, fd)}{V(('star', lo, hi), 's')})"
                parts.append(s)
            md.append(f"| {n}: {xn} (Δ vs baseline) | {parts[0]} | {parts[1]} |")
    for k, n in (("pare_merged", "PARE"), ("mean_merged", "Mean shift"), ("prompt_merged", "Prompting"), ("probe_template", "Probe + template")):
        rate = lambda FF: ("ratio", G(FF["S"], "additions_vs_baseline", k, "steer5", "n_confirmed"), G(FF["S"], "additions_vs_baseline", k, "steer5", "n_added"))
        md.append(f"| {n}: additions / confirmed rate | {V(G(F1['S'], 'additions_vs_baseline', k, 'steer5', 'n_added'), 'd')} / {V(rate(F1))} | "
                  f"{V(G(F['S'], 'additions_vs_baseline', k, 'steer5', 'n_added'), 'd')} / {V(rate(F))} |")
    md.append(f"| Top tertile − baseline confirmation (study CI) | {V(G(F1['X'], m, 'top_tertile', 'diff'), '+.3f')} [{V(G(F1['X'], m, 'top_tertile', 'study_ci', 0), '+.3f')}, "
              f"{V(G(F1['X'], m, 'top_tertile', 'study_ci', 1), '+.3f')}] | {V(G(F['X'], m, 'top_tertile', 'diff'), '+.3f')} [{V(G(F['X'], m, 'top_tertile', 'study_ci', 0), '+.3f')}, "
              f"{V(G(F['X'], m, 'top_tertile', 'study_ci', 1), '+.3f')}] |")
    for f, n in (("exactly_one", "PARE appends with exactly one sentence"), ("repeats_baseline", "PARE appends repeating a baseline sentence"),
                 ("negation", "PARE appends containing a negation")):
        md.append(f"| {n} | {V(G(F1['D'], 'conditions', 'pare', 'ALL', f), '.1%')} | {V(G(F['D'], 'conditions', 'pare', 'ALL', f), '.1%')} |")
    md.append("")
open(f"{ROOT}FINAL_NUMBERS.md", "w").write("\n".join(md) + "\n")
json.dump(SRC, open(f"{ROOT}FINAL_NUMBERS.sources.json", "w"))
print(f"written results_midl/FINAL_NUMBERS.md: {len(SRC)} sourced values")
