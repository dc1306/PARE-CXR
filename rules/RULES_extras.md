# RULES for the extra analyses (written 2026-12-07 13:05, BEFORE running any of them)

> Released copy, unchanged from the frozen original. Script names are as they were when the rules were written: the selection of X5/X6 is now `midl/fig_examples_select.py` and the figure is drawn by `midl/fig_examples_final.py`; the X6 failure case is row C of `fig_examples.pdf` (no separate `fig_failure.pdf`); the Figure 2 selection script is not part of this release.
RULES.md stays frozen (sha256 8a4fcf16…); the paper's test results above do not change. These analyses are
VALIDATION ONLY (the same 400-study subset, seed 42) and descriptive: nothing here changes the main method,
λ or any test number, and no test study is used.

## X1 Layer sensitivity (steering layer 1, 8, 16; main = 3)
- Probes, thresholds, gate and λ-independent parts unchanged (layer-31 visual probes from the main refit).
- Transport maps refitted at the new steering layer with exactly the main fitting code (same training studies, TP/FN
  definition, standardisation, 128-d PCA, Ledoit-Wolf, seeds, 3B token cap), visual-token positions as in R9.
- Steering at that layer on the 400 validation studies, λ ∈ {0.1, 0.3, 0.75, 1.5} (reduced grid, fixed now, to save
  GPU time); the main layer-3 numbers at the same 4 λ are taken from the existing λ-selection runs.
- Reported: Steer-5 macro-F1 of raw steered reports per λ, and the best of the 4, per layer and model.

## X2 PCA size (32, 64, 256; main = 128), steering layer 3
- Same as X1, but only the PCA dimension changes; probes and gate unchanged. Same 4 λ, same report.

## X3 Text checks on the final test outputs (no tuning, numbers only)
- RadGraph-F1 (local model, no external API) of baseline, PARE raw, PARE merged, probe+template, per model.
- Side/size agreement (rule-based): for each steered pathology, among studies where both the reference and the
  output mention it positively, the share where the laterality words (left/right/bilateral) and size words
  (small/moderate/large/trace) agree; for baseline, PARE merged and probe+template.
- Old numbers: the "original" evaluation (results_midl/original) compared cell by cell with RESULTS.md.

## X4 Merger sentence-splitter fix (written 2026-12-08 16:00, BEFORE any re-merge; RULES.md itself stays frozen)
- **Found** (results_midl/merger_fix/diag_merger_{8b,3b}.md): `pare.safe_merger._split_sentences` splits only where
  [.!?] is followed by whitespace AND an upper-case letter or "[". CheXagent reports carry markup ("**…**", "[…]"
  headers) in ~100% of steered outputs, so the appended "sentence" was usually a multi-sentence chunk (PARE: 93% of
  appends had >1 sentence, mean 4.8 (8B) / 3.5 (3B); 40–53% repeated a baseline sentence; ~half contained a negation).
  This contradicts the paper's description (one sentence per flagged pathology).
- **Fix (merger v2)**, only the splitting step changes:
  1. strip markup: remove every "**"; replace every bracketed header "[…]" and every line break by a sentence break;
  2. split on sentence-ending punctuation: [.!?] followed by whitespace, whatever character follows;
  3. trim; keep pieces longer than 5 characters (as before).
  Unchanged: gate and targets; negation-aware condition (baseline CheXbert class "negative" → nothing appended);
  "new finding" decided on full-report CheXbert labels of the raw texts (A2); for each new pathology append exactly one
  sentence: the first v2 sentence that CheXbert (rrg, raw sentence text) labels positive for it and that was not
  already used for another pathology; appended after the unchanged baseline with the same punctuation rule.
- Unit-tested on made-up sentences only (tests/test_safe_merger_v2.py) before any re-merge.
- **Scope:** test set, both models, every merged condition (PARE, mean, random, no gate, other map, prompting,
  8B all-token). Saved steered outputs are re-merged: no new generation, λ unchanged (8B 1.5, 3B 0.75; λ was selected
  on raw steered reports, which the merger does not touch). Raw and probe+template do not use the splitter.
- **Downstream, all re-run on v2:** CheXbert evaluation, study- and patient-level bootstrap, additions/confirmation,
  probe-tertile analysis, side/size, RadGraph-F1, tables + checker, merger diagnostic. Outputs go to
  results_midl/merger_fix/v2/ and midl_work/eval_cache_v2/; every v1 output is kept unchanged.
- **Reporting:** v1 and v2 side by side for every main-text number. v2 is the version that matches the method as
  described; v1 is kept for the record.
- **Figure 2:** re-selected from the v2 test outputs with the original rule (paper_final/fig2_example.py): 8B; gate
  fired for k; reference CheXbert-positive for k; baseline blank for k; v2 merger appended a sentence for k; that
  sentence has a size/severity/laterality/location descriptor; prefer the previous example if still valid, else the
  shortest baseline + reference. Rendered on the server only; image, ID and text are never displayed in chat.

## X5 Qualitative examples, appendix figure (written 2026-12-08 18:38, BEFORE the selection script was run)
- Data: CheXagent-8B test outputs, λ = 1.5, merger v2 (official). Selection is automatic by the fixed score below;
  nobody looks at candidate texts. Script: midl/fig_examples.py; outputs midl_work/figures/fig_examples.{pdf,png}.
- Candidate (study, pathology p), all required: reference CheXbert-positive for p; baseline report does not mention p
  (CheXbert classification blank for p); the v2 merger appended exactly one sentence for p (and the markup-aware
  splitter finds exactly one sentence in it); CheXbert labels that sentence positive for p; probe+template appended
  its fixed sentence for p.
- Exclusion (contradiction): the PARE sentence and the reference both state a side for p and the sides differ, or
  both state a size/severity for p and the sizes differ (rule-based parser of X3, results_midl/side_size.md).
- Score: +2 PARE sentence states the same side as the reference; +2 same size/severity; +1 probe score for p in the
  top tertile of PARE additions (cut-off from results_midl/eval/summary_extras.json, 8B); +1 baseline report ≤ 60
  words. Ties: smaller study ID.
- Picks: (A) the top Pleural Effusion candidate; (B) the top candidate among Atelectasis and Cardiomegaly together
  (higher score; tie → smaller study ID); (C) the top Edema candidate (reported: whether it is the fig2_v2 case).
- Panel per row: the frontal X-ray; the first reference sentence mentioning p positively; the baseline shortened to
  its sentences about the same region (at most two, joined by "[...]"); PARE's added sentence (green); the template
  sentence (orange); side/size words in bold where they match the reference; a tick/cross line for finding / side /
  size. No IDs, dates, names or text other than the reports and row headings.

## X6 Failure case for the limitations panel (written with X5)
- Candidate: the v2 merger appended a sentence for p (any steered pathology) and the reference is NOT CheXbert-
  positive for p (an unconfirmed addition). Pick the one with the highest probe score for p (a confident miss);
  ties: smaller study ID. Same layout as X5; outputs midl_work/figures/fig_failure.{pdf,png}.
