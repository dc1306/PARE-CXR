# RULES — fixed BEFORE any refit or selection run (written 2026-12-05, the first author's decisions of 2026-12-05)

> Released copy of the frozen rules file. The only change from the frozen original is that the first author's first name is replaced by "the first author".

These rules are fixed now and are not changed after seeing any result. Any later change gets a dated entry
below the line, with the reason.

## R1 Reference labels (everywhere: training TP/FN split, probe targets, validation thresholds, λ selection, test)
CheXbert (`f1chexbert` 0.0.2, `rrg` mode: uncertain → positive, blank/negative → 0) on the reference **findings** section,
after the evaluation normalisation `clean(text).lower()`. Only studies with a non-empty findings section are used.

## R2 Data
- Training: the same 15,000 studies sampled before (seed 42, `pare_13/train_manifest.json`), restricted to those with
  findings (10,402). No resampling.
- Validation: the official MIMIC-CXR `validate` split manifest (1,808 studies), restricted to those with findings (1,207).
- Test: all 2,255 test studies with findings. Test studies are never used to choose anything.

## R3 Probes and gate
- Logistic regression (L1, C = 0.01, liblinear, class_weight balanced, random_state 42) on standardised layer-31 features,
  as before.
- Main probe for **both** models: mean over the layer-31 **visual tokens only**. Old 8B all-token probe = ablation only.
- Threshold per pathology: Youden's J on the validation studies with findings (R2).

## R4 Transport maps
Fitted on training studies with findings: FN = (R1 reference positive) and (CheXbert on the model's own baseline
report negative); TP = both positive. Steering layer 3, PCA 128, Ledoit-Wolf Gaussian map, same code as before;
minimum 50 studies per group.

## R5 Steering strength λ (both models, chosen separately per model)
- Selection set: a fixed random subset of validation studies with findings, drawn once with seed 42
  (size fixed in R7) and saved to `midl_work/selection/val_subset.json` before any steering run.
- Grid: {0.05, 0.1, 0.13, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5}.
- Criterion: macro-F1 over the 5 steered labels (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion)
  of the **raw steered reports** (unsteered studies keep the baseline report), against R1 labels.
- Highest wins; ties (equal when rounded to 4 decimals) go to the smaller λ.
- Every control (mean shift, random shift, no gate, other pathology's map) uses the same λ as main PARE (no own tuning).

## R6 Evaluation
- 2,255 test studies with findings. Metrics: micro- and macro-F1 over the 5 steered labels and over all 14 labels,
  plus the old All-13 macro; per-label F1, sensitivity, specificity.
- Paired study-level bootstrap, 5,000 resamples, seed 2027, 95% percentile intervals of (condition − baseline).
- All tables are written by script (`results_midl/tables/`); no hand-typed numbers.
- No threshold or setting is tuned on test results.

## R7 Sizes and seeds
- λ selection subset: 400 validation studies with findings (seed 42). This is a trade-off between GPU time
  (9 λ values × 400 studies × 2 models) and noise (the old 200-study sweeps could not separate λ values).
- Random-shift control: seed 2027, Gaussian direction rescaled per token to the norm of the PARE displacement of that token.

## R8 Conditions (exact definitions, fixed before running)
All use the same probes, thresholds, merger (`safe_merge_negation_aware`) and λ as main PARE, unless stated otherwise.
Studies where the gate does not fire keep the baseline report in every condition (except "no gate").
- **PARE**: Δ(x) = λ Σ_{p fired} [T_p(x) − x] at layer 3 on the visual tokens (Gaussian map T_p in the 128-d PCA space,
  mapped back), added once at prefill.
- **Mean shift (A = I)**: as PARE but T_p(x) = x + (μ_t − μ_s), i.e. the same constant displacement for every token.
- **Random shift**: per study and token, a Gaussian random direction scaled to the norm of that token's PARE
  displacement. Generator `numpy.random.default_rng([2027, study_index])`, so shards are reproducible.
- **No gate**: all 5 maps applied to every study; the merger treats all 5 as fired.
- **Other pathology's map**: for each fired pathology p, the map of the next pathology in the fixed cycle
  Atelectasis → Cardiomegaly → Consolidation → Edema → Pleural Effusion → Atelectasis is applied; the merger still
  uses the fired pathologies.
- **Probe-gated prompting**: no steering. For gated studies, a second generation with the original prompt plus one
  sentence naming the fired pathologies (exact wording: R10, approved); same merger.
- **Probe + template**: no generation; a fixed CheXbert-positive sentence per fired pathology, appended under the same
  conditions as the merger (as in the original evaluation).

## R9 Visual tokens (exact)
- CheXagent-2-3B: the image block has 1,024 positions. The temporary image path (fixed at 28 characters,
  `/tmp/pare_midl/` + 9 characters + `.png`) occupies the first 28 positions as image-pad markers; the probe (layer-31
  mean) and steering (layer 3) use the remaining **996** image positions, identical to the saved training features
  (0d: bit-identical). The model replaces the whole block with image features (0d: path content and length have no
  effect on reports or features).
- CheXagent-8B: the 128 query tokens at prefill positions 0–127 (128 for one or two images; 0d measured).
  Probe = layer-31 mean over these 128 positions; steering = layer 3 at these 128 positions.
- Reuse (0d): 3B baseline reports and features are reused (bit-identical). 8B baseline reports (test and training)
  and 8B features are regenerated in one pass, because 0d showed 19/20 identical reports and ~1% feature noise.

## R10 Exact prompts (approved by the first author 2026-12-05, evening)
Indication handling for all: `ind = section_indication or "None provided"`. Decoding for all: greedy
(do_sample=False, num_beams=1, max_new_tokens=512, temperature=1.0, top_p=1.0, use_cache=True).
- Baseline / PARE / all steering controls, question text Q =
  `Given the indication: "{ind}", write a structured findings section for the CXR.`
  - 8B input: ` USER: <s>{Q} ASSISTANT: <s>` with the study's images (up to 2).
  - 3B input: chat template, system "You are a helpful assistant.", human = [image (28-char temp path), Q].
- Probe-gated prompting: identical, except Q is followed by one space and exactly one sentence:
  `Pay particular attention to whether the following are present: {flagged}.` where {flagged} = fired pathologies in
  the fixed order Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion, lower-cased, joined by ", ".

## R11 Sanity tests required before any test-set run (audit items 7–9)
On 20 validation studies per model: λ = 0 reproduces the unsteered report exactly; a shard run in two parts (resumed)
equals a fresh run, with no duplicated or missing studies; mean-shift displacement identical for every token and equal
to (μ_TP − μ_FN) mapped back; random-shift per-token norms equal PARE's (relative 1e-5); other-map table printed.
Resume test = the first run is killed in the middle of writing a record, then resumed.
Baseline equivalence (20 training studies per model): the unsteered report produced by the steering script equals the
baseline report used for unsteered studies (8B: the regenerated pass; 3B: the saved baseline) and its features match
the training features (3B: bit-identical; 8B: max abs difference ≤ 1e-2, value reported).
Test-set runs are blocked in code unless `midl_work/AUDIT_PASSED` exists and RULES.md matches its frozen hash.

## R12 Failed generations (added before any test run, second review)
A generation that raises a non-fatal error is recorded as an empty output (all labels 0) with the error tied to its
output key; it is never dropped. GPU/CUDA faults, type/index/value errors and assertion failures are never recorded
as outputs: the shard stops and resumes from its checkpoint. A shard stops after more than 3 errors (or 2 in a row).
If any condition has failed generations for more than 0.5% of the 2,255 test studies, the evaluation stops and
reports it instead of producing tables. CheXbert labels were verified identical in both conda environments
(3,408 validation texts, 0 differences; results_midl/audit_label_envs.json).

---
## Amendments (dated, with reason)
- **A1, 2026-12-05 ~23:50.** R10 (exact prompts, after the first author approved the wording) and R11 (sanity tests, the first author's
  quality gate) were added before any steering run; R11 extended with the kill-and-resume test and the
  baseline-equivalence check requested by the independent review. No result had been produced when these were written.
- **A2, 2026-12-05 ~23:50 (documented exception to R1).** The paper merger (`safe_merge_negation_aware`) and the
  probe+template gate run CheXbert on the raw (not cleaned) sentence text inside the merger, exactly as the original
  code. This is kept unchanged on purpose (R8: same merger as the paper); R1 cleaning applies to every label used for
  fitting, selection and evaluation. To be stated in the methods.
- **A3, 2026-12-06, DECIDED by the first author (option b, cyclic).** Found by the independent review before any test run: the R8
  "other pathology's map" overlapped PARE when neighbouring pathologies fired. New definition, replacing that R8 bullet:
  for each fired pathology p, apply the map of the **next pathology in the cycle Atelectasis → Cardiomegaly →
  Consolidation → Edema → Pleural Effusion → Atelectasis that did NOT fire** (maps may repeat, so the number of maps
  applied equals the number of fired pathologies, as in PARE). The merger still uses the fired pathologies. If all
  five fired there is no valid control: the study keeps the baseline report and is **counted and reported**
  ("no valid control").
- **A4, 2026-12-06, the first author.** The 8B λ selected by R5 is 1.5, the **largest value of the grid** (edge of the grid).
  It is kept as selected; the grid is NOT extended. To be stated in the paper.
- **A5, 2026-12-06, the first author.** On validation, 3B raw steered reports were below the 3B baseline at every λ (best
  −0.0025, λ = 0.75). No rule is changed because of this; the test-set result is reported whatever it shows.
