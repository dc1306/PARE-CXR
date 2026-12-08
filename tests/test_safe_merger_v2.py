"""Tests of the merger v2 sentence splitter (RULES_extras X4), on made-up sentences only.
Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare.safe_merger import _split_sentences, _split_sentences_v2, safe_merge_negation_aware
from test_safe_merger import FakeCheXbert

S = FakeCheXbert()
MARKED = ("**Lungs:** The lungs are clear.** **Pleura:** There is a small right effusion. no pneumothorax.** "
          "[Section: Heart] The heart is enlarged.")


def test_old_splitter_fails_on_markup():
    # the bug: one 'sentence' spans several sentences when markup follows the full stop
    assert any(s.count(".") > 1 for s in _split_sentences(MARKED))


def test_v2_strips_markup_and_splits_every_sentence():
    assert _split_sentences_v2(MARKED) == [
        "Lungs: The lungs are clear.",
        "Pleura: There is a small right effusion.",
        "no pneumothorax.",
        "The heart is enlarged.",
    ]


def test_v2_splits_before_lowercase_and_after_question_or_bang():
    assert _split_sentences_v2("Mild edema. small left effusion! Is there atelectasis? yes.") == [
        "Mild edema.", "small left effusion!", "Is there atelectasis?"]          # "yes." is too short


def test_v2_line_breaks_and_headers_end_sentences():
    out =_split_sentences_v2("Findings line\nThe heart is enlarged [Impression] Mild edema seen")
    assert out == ["Findings line", "The heart is enlarged", "Mild edema seen"]


def test_v2_empty():
    assert _split_sentences_v2("") == [] and _split_sentences_v2("** ** [x]") == []


def test_merge_v2_appends_exactly_one_sentence_per_pathology():
    base = "**Lungs:** The lungs are clear."
    st = MARKED + " Mild pulmonary edema is present. Edema again noted."
    merged, acts = safe_merge_negation_aware(base, st, ["Pleural Effusion", "Cardiomegaly", "Edema"], S,
                                             _split_sentences_v2)
    added = merged[len(base):].strip()
    assert merged.startswith(base)
    assert added == "There is a small right effusion. The heart is enlarged. Mild pulmonary edema is present." \
        or added == "Pleura: There is a small right effusion. The heart is enlarged. Mild pulmonary edema is present."
    assert acts == {"Pleural Effusion": "appended", "Cardiomegaly": "appended", "Edema": "appended"}
    assert "**" not in added and "pneumothorax" not in added and "clear" not in added


def test_merge_v2_respects_negated_baseline():
    merged, acts = safe_merge_negation_aware("No effusion.", "There is a small right effusion.",
                                             ["Pleural Effusion"], S, _split_sentences_v2)
    assert merged == "No effusion." and acts["Pleural Effusion"] == "baseline_negated"


def test_default_merger_unchanged():
    # without a splitter argument the original behaviour (and the old splitter) is used
    a = safe_merge_negation_aware("The lungs are clear.", MARKED, ["Pleural Effusion"], S)
    b = safe_merge_negation_aware("The lungs are clear.", MARKED, ["Pleural Effusion"], S, _split_sentences)
    assert a == b
