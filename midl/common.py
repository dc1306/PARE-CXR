"""Shared code for the MIDL-2027 corrected pipeline (see results_midl/RULES.md).

No script built on this module prints report text, per-study labels or IDs.
"""
import os, re, json, time, hashlib
import numpy as np

# ---- locations: environment variables, or an untracked midl/local_paths.py defining LOCAL = {NAME: path} ----
try:
    from local_paths import LOCAL                         # machine-specific, git-ignored
except ImportError:
    LOCAL = {}


def _p(name, default=None):
    v = os.environ.get(name) or LOCAL.get(name) or default
    if v is None:
        raise RuntimeError(f"Set {name} (environment variable or midl/local_paths.py); see README, 'MIDL 2027'.")
    return v


PROJ = _p("PARE_MIDL_ROOT")                               # results -> {PROJ}/results_midl
W = _p("PARE_MIDL_WORK", f"{PROJ}/midl_work")             # all new outputs
MERGER = _p("PARE_MERGER", "v2")                          # v2 (official, RULES_extras X4); v1 = original splitter, archived
assert MERGER in ("v1", "v2")
RES = _p("PARE_RESULTS_OUT", f"{PROJ}/results_midl" + ("" if MERGER == "v2" else "/v1_merger_archive"))   # evaluation outputs
CACHE = _p("PARE_EVAL_CACHE", f"{W}/eval_cache" + ("_v2" if MERGER == "v2" else ""))   # per-study labels/texts, never printed
TOOLS = _p("PARE_MIDL_TOOLS", f"{W}/scripts_midl")         # run_guarded.py / queue helpers (optional)
_OUT = _p("PARE_OUT", "outputs")                          # outputs of scripts/01-05 (read only here)
D8T = _p("PARE_DIR_TEST_8B", f"{_OUT}/test_set_and_baseline_8b")      # step 1: test manifest
D8TV = _p("PARE_DIR_TRAINVAL_8B", f"{_OUT}/trainval_features_8b")     # step 2: train/val manifests
D3B = _p("PARE_DIR_3B", f"{_OUT}/baseline_and_components_3b")         # steps 4-5: 3B reports and features
OLD_ROOT, NEW_ROOT = (_p("PARE_IMG_REMAP", "=>").split("=>") + [""])[:2]   # optional image-path prefix rewrite


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # this repository


def mimic_split_csv():
    import glob
    c = glob.glob(f"{_p('MIMIC_CXR_JPG')}/*split*.csv*")
    assert len(c) == 1, f"expected one split csv, found {len(c)}"
    return c[0]

STEER_5 = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
L14 = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
       "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
       "Support Devices", "No Finding"]
IDX = {l: i for i, l in enumerate(L14)}
OTHER_MAP = {STEER_5[i]: STEER_5[(i + 1) % 5] for i in range(5)}     # R8 fixed cycle
LAMBDA_GRID = [0.05, 0.1, 0.13, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
clean = lambda x: re.sub(r"\s+", " ", re.sub(r"\[.*?\]", "", x).replace("**", "")).strip()

MANIFESTS = {"train": f"{D8TV}/train_manifest.json", "val": f"{D8TV}/val_manifest.json",
             "test": f"{D8T}/study_test_manifest.json"}


def remap(p):
    return NEW_ROOT + p[len(OLD_ROOT):] if OLD_ROOT and p.startswith(OLD_ROOT) else p


def load_manifest(split):
    m = json.load(open(MANIFESTS[split]))
    for s in m:
        s["image_paths"] = [remap(p) for p in s["image_paths"]]
    return m


def has_findings(s):
    return bool((s.get("section_findings") or "").strip())


def findings_idx(man):
    return [i for i, s in enumerate(man) if has_findings(s)]


def val_subset(man, n=400, seed=42):
    """R5/R7: fixed random subset of validation studies with findings; saved once, then only re-read."""
    path = f"{W}/selection/val_subset.json"
    fi = findings_idx(man)
    if os.path.exists(path):
        d = json.load(open(path))
        assert d["n"] == n and d["seed"] == seed and set(d["idx"]) <= set(fi)
        return d["idx"]
    rng = np.random.default_rng(seed)
    idx = sorted(int(fi[i]) for i in rng.choice(len(fi), n, replace=False))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"                          # atomic: concurrent callers never see a partial file
    json.dump(dict(n=n, seed=seed, rule="random subset of validation studies with non-empty findings",
                   n_pool=len(fi), idx=idx, created=time.strftime("%Y-%m-%d %H:%M:%S")), open(tmp, "w"))
    os.replace(tmp, path)
    return idx


# ---------------- labels ----------------
class Labeler:
    """CheXbert rrg (uncertain->1) and classification modes, cached by text."""
    def __init__(self, device="cuda:0"):
        from f1chexbert import F1CheXbert
        self.s = F1CheXbert(device=device); self.cache = {}

    def rrg(self, text):
        t = clean(text).lower() if text else ""
        if not t:
            return [0] * 14
        k = ("rrg", t)
        if k not in self.cache:
            raw = self.s.get_label(t, mode="rrg")
            self.cache[k] = [int(raw[j]) if j < len(raw) and raw[j] != "" else 0 for j in range(14)]
        return self.cache[k]

    def many(self, texts):
        return np.array([self.rrg(t) for t in texts], dtype=np.int8)


def ref_labels(split, man, device="cuda:0"):
    """R1: CheXbert(rrg) on clean(findings).lower(); cached per split (all studies; empty findings -> zeros)."""
    path = f"{W}/refit/ref_labels_{split}.npy"
    if split == "train" and not os.path.exists(path) and os.path.exists(f"{W}/0b/ref_findings_chexbert_train.npy"):
        path = f"{W}/0b/ref_findings_chexbert_train.npy"       # computed by 0b with the identical rule
    if os.path.exists(path):
        y = np.load(path)
    else:
        L = Labeler(device)
        y = L.many([s.get("section_findings") or "" for s in man])
        os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, y)
    assert y.shape == (len(man), 14), f"reference label cache {path} has shape {y.shape}, expected ({len(man)}, 14)"
    return y


# ---------------- steering displacements (R8) ----------------
def _map_terms(mm):
    import torch
    return {k: torch.tensor(mm[k]) for k in ("sc_mean", "sc_scale", "pca_mean", "pca_comp", "mu_s", "mu_t", "A")}


def displacement(tokens, maps, kind="pare"):
    """tokens: (n_vis, d) float32 torch tensor at the steering layer. maps: list of map dicts (already chosen).
    kind: 'pare' (Gaussian map) or 'mean' (A = I). Returns sum over maps of T(x) - x (lambda NOT applied)."""
    import torch
    total = torch.zeros_like(tokens)
    for mm in maps:
        t = _map_terms(mm)
        if kind == "mean":          # A = I: displacement is the constant (mu_t - mu_s) mapped back, same for every token
            const = ((t["mu_t"] - t["mu_s"]) @ t["pca_comp"]) * (t["sc_scale"] + 1e-8)
            total += const.expand_as(tokens)
            continue
        if kind != "pare":
            raise ValueError(kind)
        x_sc = (tokens - t["sc_mean"]) / (t["sc_scale"] + 1e-8)
        x_pca = (x_sc - t["pca_mean"]) @ t["pca_comp"].T
        moved = t["mu_t"] + (x_pca - t["mu_s"]) @ t["A"].T
        total += (moved - x_pca) @ t["pca_comp"] * (t["sc_scale"] + 1e-8)
    return total


def random_like(delta, study_index):
    """R8 random shift: per-token Gaussian direction with the same norm as the given displacement."""
    import torch
    rng = np.random.default_rng([2027, int(study_index)])
    r = torch.tensor(rng.standard_normal(tuple(delta.shape)), dtype=delta.dtype)
    r = r / r.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return r * delta.norm(dim=1, keepdim=True)


def other_maps(fired):
    """RULES A3: for each fired p (in order), the next pathology in the STEER_5 cycle that did not fire. [] if all fired."""
    out = []
    if len(set(fired)) == len(STEER_5):
        return out
    for p in fired:
        k = STEER_5.index(p)
        out.append(next(STEER_5[(k + s) % 5] for s in range(1, 5) if STEER_5[(k + s) % 5] not in fired))
    return out


def condition_delta(cond, tokens, fired, comp, lam, study_index):
    """Steering displacement for one study under condition `cond` (R8). Returns (delta or None, targets_for_merger)."""
    mm = comp["monge_maps"]
    if cond in ("pare", "random"):
        if not fired: return None, []
        d = displacement(tokens, [mm[p] for p in fired], "pare")
        if cond == "random": d = random_like(d, study_index)
        return lam * d, fired
    if cond == "mean":
        if not fired: return None, []
        return lam * displacement(tokens, [mm[p] for p in fired], "mean"), fired
    if cond == "nogate":
        return lam * displacement(tokens, [mm[p] for p in STEER_5], "pare"), list(STEER_5)
    if cond == "othermap":                      # RULES A3: next NON-fired pathology in the cycle; none if all 5 fired
        if not fired: return None, []
        om = other_maps(fired)
        if not om: return None, fired           # no valid control: baseline kept, counted in the evaluation
        return lam * displacement(tokens, [mm[q] for q in om], "pare"), fired
    raise ValueError(cond)


# ---------------- run bookkeeping ----------------
def file_hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


class Shard:
    """Resumable shard writer: records appended to a JSONL file; checkpoint = what is already there.
    - exclusive lock on the file: a second writer on the same shard stops immediately;
    - a partial last line (process killed mid-write) is cut off before appending, and reported;
    - duplicate study indices are an error."""
    def __init__(self, path):
        import fcntl
        self.path = path; os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a+b")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is writing {path}; refusing to start a second writer")
        self.f.seek(0); data = self.f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            self.f.truncate(cut); data = data[:cut]
            print("[Shard] removed one partial last record left by an interrupted run", flush=True)
        self.done = set()
        for line in data.decode("utf-8").splitlines():
            i = json.loads(line)["i"]
            assert i not in self.done, f"duplicate study index in {path}"
            self.done.add(i)
        self.f.seek(0, 2)

    def write(self, rec):
        assert rec["i"] not in self.done, "duplicate study index"
        self.f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")); self.f.flush(); os.fsync(self.f.fileno())
        self.done.add(rec["i"])
