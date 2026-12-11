# PARE-CXR

Code for **PARE: Pathology-aware Representation Enhancement for Recovering Omitted Findings in Automated Chest X-ray Report Generation** (submitted to MIDL 2027).

PARE recovers findings that a vision-language model represents internally but leaves out of its report. A late-layer probe (layer 31, mean of the visual tokens) flags pathologies the model has probably seen. For each flagged pathology, a Gaussian (Monge) transport map, fitted between the early-layer (layer 3) visual-token representations of studies the model reported (true positives) and studies it missed (false negatives), shifts the visual tokens once, at prefill. A negation-aware merger then appends at most one new sentence per flagged pathology to the unchanged baseline report. The model weights stay frozen.

Models: CheXagent-8B (`StanfordAIMI/CheXagent-8b`, λ = 1.5) and CheXagent-2-3B (`StanfordAIMI/CheXagent-2-3b`, λ = 0.75). λ is selected on 400 validation studies; the test set is used only once, for the final evaluation.

## Data

All experiments use [MIMIC-CXR-JPG v2.0.0](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) with the free-text reports of [MIMIC-CXR v2.0.0](https://physionet.org/content/mimic-cxr/2.0.0/), and the official train / validation / test split. Both require credentialed PhysioNet access and a signed data use agreement. **This repository contains no data, reports, identifiers, model outputs or fitted components.** Everything is rebuilt from the official files by the scripts. `release_check.py` (below) verifies this before every release.

## Setup

Three environments:

| Environment | Python | Used for |
|---|---|---|
| `chexagent_env` | 3.10 | CheXagent-8B: generation, features and fitting; CheXbert evaluation of both models |
| `chexagent3b` | 3.11 | CheXagent-2-3B: generation, features and fitting |
| `pare-radgraph` | 3.11 | RadGraph-F1 only (`radgraph==0.1.18`, model `radgraph-xl`) |

```bash
conda create -n chexagent_env python=3.10 -y && conda activate chexagent_env && pip install -r requirements/requirements-8b.txt
conda create -n chexagent3b python=3.11 -y && conda activate chexagent3b && pip install -r requirements/requirements-3b.txt
conda create -n pare-radgraph python=3.11 -y && conda activate pare-radgraph && pip install -r requirements/requirements-radgraph.txt
```

Keep the first two names: the environment locks are named after them, and every run records their digest.

The requirement files are `pip freeze` snapshots. Versions used for the paper:

| | CheXagent-8B, its fitting, and CheXbert | CheXagent-3B and its fitting | RadGraph-F1 |
|---|---|---|---|
| Python | 3.10.20 | 3.11.15 | 3.11.15 |
| PyTorch (CUDA) | 2.1.2 (12.1) | 2.6.0 (12.4) | 2.8.0 (12.6) |
| Transformers | 4.37.2 | 4.40.0 | 4.46.3 |
| scikit-learn | 1.2.2 | 1.5.2 | – |
| NumPy | 1.26.4 | 2.4.6 | 2.4.6 |
| [f1chexbert](https://pypi.org/project/f1chexbert/) (downloads the CheXbert checkpoint on first use) | 0.0.2 | 0.0.2 | – |
| radgraph (`radgraph-xl`) | – | – | 0.1.18 |

**Environment lock.** After installing, record each environment once; every run then stops if a package changed:

```bash
conda activate chexagent_env && python midl/envguard.py --lock chexagent_env
conda activate chexagent3b   && python midl/envguard.py --lock chexagent3b
```

GPU jobs are started through `midl/run_guarded.py <script> [args]`. It runs the check, then the script, with `flash_attn` hidden, so transformers uses its standard attention, as in all paper runs.

Locations are read from environment variables (or from an untracked `midl/local_paths.py` that defines `LOCAL = {NAME: path}`):

```bash
export MIMIC_CXR_JPG=/path/to/mimic-cxr-jpg/2.0.0          # files/ and the mimic-cxr-2.0.0-*.csv files
export MIMIC_CXR_REPORTS=/path/to/mimic-cxr-reports/files  # p10/ ... p19/
export PARE_OUT=/path/to/outputs                           # outputs of scripts/01-05 (manifests, 3B baseline)
export PARE_MIDL_ROOT=/path/to/project                     # results go to $PARE_MIDL_ROOT/results_midl
export PARE_MIDL_WORK=$PARE_MIDL_ROOT/midl_work            # runs, components, caches
```

Select a GPU with `CUDA_VISIBLE_DEVICES`; every script uses one GPU. Long runs take `--shard i --nshards n` and resume from checkpoints.

**CheXagent-2-3B image paths.** Its tokenizer writes the image path into the prompt, so the path length changes the number of visual tokens. The scripts save each image to a temporary path of fixed length (28 characters), which gives 996 visual tokens. Do not change it.

## Reproducing the paper

The analysis rules were written before the test set was opened. They are in [`rules/`](rules/): [`rules/RULES.md`](rules/RULES.md) (frozen; the pipeline and its amendments A1–A5) and [`rules/RULES_extras.md`](rules/RULES_extras.md) (layer / PCA sensitivity, side/size and RadGraph checks, the merger sentence splitter X4, the figure-selection rules X5/X6). Each script's docstring names the rule it implements.

**Test-set gate.** `midl/steer.py --split test` refuses to run until the protocol is frozen and audited:

```bash
mkdir -p $PARE_MIDL_ROOT/results_midl && cp rules/RULES.md $PARE_MIDL_ROOT/results_midl/RULES.md
sha256sum $PARE_MIDL_ROOT/results_midl/RULES.md > $PARE_MIDL_WORK/RULES.sha256
# run the audit scripts (below) on the validation outputs; when all pass:
touch $PARE_MIDL_WORK/AUDIT_PASSED
```

Test runs also refuse uncommitted changes in `midl/`, `scripts/` or `pare/`.

### 1. Manifests and baselines (shared with the earlier version)

| Script | Env | What it does |
|---|---|---|
| `scripts/01_test_set_and_baseline_8b.py` | 8b | Test manifest (official test split) and CheXagent-8B baseline reports |
| `scripts/02_trainval_features_8b.py` | 8b | Train / validation manifests |
| `scripts/04_baseline_3b.py`, `scripts/05_fit_components_3b.py` | 3b | CheXagent-2-3B baseline reports and training features (the MIDL components are refitted by `midl/fit.py`) |

### 2. MIDL pipeline (`midl/`)

| Step | Command | Env | What it does |
|---|---|---|---|
| A | `midl/stageA_8b.py <shard> <nshards>` (runs `midl/gen_features_8b.py` per split) | 8b | 8B layer-3 / layer-31 features on train and validation (studies with findings), training baseline reports, test baseline |
| B | `midl/fit.py --model M` | M | Probes (L1 logistic, layer 31), Youden thresholds on validation, PCA-128 Gaussian transport maps (layer 3) for the five steered pathologies |
| C | `midl/steer.py --model M --split val --lams 0.05,...,1.5` then `midl/select_lambda.py --model M` | M | λ selection on 400 validation studies (Steer-5 F1 of the raw steered reports) |
| D | `midl/steer.py --model M --split test --cond C [--probe alltoken]` | M | Test generation for every condition: `pare`, `nogate`, `mean`, `random`, `othermap`, `prompt` (8B also `--probe alltoken`); `midl/test_jobs.py` prints the full list of shard commands |
| E | `midl/evaluate_midl.py --model M --supp 1` | 8b | CheXbert labels, merger (v2, `PARE_MERGER=v2`, the default), Steer-5 / All-13 / Micro-14 F1, paired study bootstrap (5,000, seed 2027), additions |
| F | see below | | Tables, appendix statistics and figures |

### 3. Tables and appendix (all print aggregates only)

| Paper item | Script | Output (in `results_midl/`) |
|---|---|---|
| Table 1, per-label tables (LaTeX) | `midl/make_tables.py`, checked by `midl/check_tables.py` | `tables/*.tex`, `tables/*.md` |
| Patient-level bootstrap, probe AUROC / gate, per-label F1 (14), confidence tertiles | `midl/summary_extras.py` | `summary_extras.md`, `eval/summary_extras.json` |
| Added findings, gate rates on validation vs test | `midl/supp_report.py` | `supp_report.md`, `eval/gate_rates.json` |
| Support rate of additions vs the baseline's own labels; tertiles | `midl/supp_precision.py` | `supp_report.md`, `eval/supp_precision.json` |
| Side / size agreement (rules in `midl/sidesize_rules.py`) | `midl/side_size.py` | `side_size.md`, `eval/side_size.json` |
| Merger diagnostic (sentences per append, repeats, negations, side/size) | `midl/diag_merger.py --model M` | `diag_merger_M.{md,json}` |
| RadGraph-F1 (partial) and its patient bootstrap | `midl/radgraph_f1.py --model M`, `midl/radgraph_cluster.py` (env `pare-radgraph`) | `radgraph_M.md`, `radgraph_cluster.md`, `eval/radgraph_*` |
| Layer / PCA sensitivity (validation) | `midl/fit_layer.py --model M --layer L`, `midl/fit.py --pca P --tag ...`, `midl/sens_summary.py` | `sensitivity.md` |
| λ curves | `midl/select_lambda.py` | `lambda_selection_M.md` |
| Paper facts and compute cost | `midl/paper_facts.py` | `paper_facts.md` |
| All final numbers, with sources | `midl/final_numbers.py`, checked by `midl/check_final.py` | `FINAL_NUMBERS.md` |
| Qualitative figure: one figure with rows A, B and failure case C (rules X5 / X6) | `midl/fig_examples_select.py` (selection), then `midl/fig_examples_final.py` (draws it with the layout in `midl/render_examples.py`) | `midl_work/figures/fig_examples_selection.json`, `midl_work/figures/fig_examples.pdf` |

Audit scripts (`midl/audit_*.py`, `check_*.py`, `sanity_displacements.py`, `label_env_check.py`, `diag_steering_effect.py`) re-check splits, patient overlap, condition definitions, displacements, the unsteered baseline and checkpoint/resume behaviour.

## Tests and release check

```bash
python -m pytest tests/      # merger (v1 and v2 splitter) and side/size rules, on made-up sentences only
python release_check.py      # no data files, MIMIC-style identifiers, absolute paths or personal names in tracked files
```

## Fitted components

The probes, thresholds and transport maps are fitted on MIMIC-CXR, so they are not distributed (PhysioNet data use agreement). Steps A–B regenerate them.

## Repository layout

```
midl/               MIDL 2027 pipeline (shared settings in midl/common.py), evaluation, tables, figures, checkers
rules/              analysis rules fixed before the test runs (RULES.md, RULES_extras.md)
pare/safe_merger.py append-only negation-aware merger (v2 splitter: _split_sentences_v2)
pare/paths.py       data and output locations for scripts/01-05
scripts/            shared preprocessing (01-05) and the earlier pipeline (06-09)
tests/              unit tests on made-up sentences
requirements/       pinned environments
release_check.py    pre-release scan
RESULTS.md          results of the earlier (ISBI) version, kept for the record
```

## License

MIT (see `LICENSE`). MIMIC-CXR data remain subject to the PhysioNet credentialed health data use agreement. The CheXagent, CheXbert and RadGraph weights are subject to their own licenses.
