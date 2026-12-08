"""Tests of the rule-based side / size parser (midl/sidesize_rules.py) on made-up sentences (no MIMIC data)."""
import os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "midl"))
from sidesize_rules import parse

CASES = [("Small left pleural effusion.", "Pleural Effusion", (True, {"left"}, "small")),
         ("No pleural effusion or pneumothorax.", "Pleural Effusion", (False, set(), None)),
         ("Moderate bilateral pleural effusions, larger on the right.", "Pleural Effusion", (True, {"left", "right"}, "moderate")),
         ("Bibasilar atelectasis.", "Atelectasis", (True, {"left", "right"}, None)),
         ("The heart is moderately enlarged.", "Cardiomegaly", (True, set(), "moderate")),
         ("Mild cardiomegaly; no edema.", "Edema", (False, set(), None)),
         ("Mild pulmonary edema.", "Edema", (True, set(), "small")),
         ("Right lower lobe consolidation. Small left effusion.", "Consolidation", (True, {"right"}, None)),
         ("Severe cardiomegaly.", "Cardiomegaly", (True, set(), "large"))]


@pytest.mark.parametrize("text,pathology,expected", CASES)
def test_parse(text, pathology, expected):
    got = parse(text, pathology)
    assert (got[0], set(got[1]), got[2]) == expected
