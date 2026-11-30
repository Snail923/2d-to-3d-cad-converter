"""Parsing and validating model answers (malformed output handling)."""
import pytest

from layer3.schemas import load
from layer3.vision.response_parser import ResponseParseError, _mini_validate, extract_json, validate


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    'Sure! Here is the result:\n```json\n{"a": 1}\n```\nHope it helps.',
    '<think>let me look</think>{"a": 1}',
    'The answer is {"a": 1,} as JSON',
    "{'a': 1}".replace("'", '"'),
    '```\n{"a": 1, "b": [1, 2,],}\n```',
])
def test_extract_json_repairs_syntax_only(text):
    assert extract_json(text)["a"] == 1


def test_python_literals_and_smart_quotes():
    assert extract_json('{“ok”: True, "x": None}') == {"ok": True, "x": None}


def test_no_json_raises():
    with pytest.raises(ResponseParseError):
        extract_json("I cannot see the image.")
    with pytest.raises(ResponseParseError):
        extract_json("")


def test_strings_with_braces_are_kept():
    assert extract_json('noise {"t": "a } b", "n": 2} tail')["t"] == "a } b"


def _ans(**kw):
    a = {"analysis": "x", "decision": "confirm", "element_type": "door", "observed_evidence": ["arc"],
         "confidence": 0.8, "requires_manual_review": False, "explanation": "y"}
    a.update(kw)
    return a


def test_schema_validation_reports_problems():
    s = load("candidate_response")
    assert validate(_ans(), s) == []
    errs = validate(_ans(decision="maybe", confidence=1.4), s)
    assert any("decision" in e for e in errs) and any("confidence" in e for e in errs)
    bad = _ans()
    del bad["element_type"]
    assert validate(bad, s)


def test_builtin_validator_agrees_without_jsonschema():
    s = load("inspection_response")
    good = {"status": "completed", "analysis": "a", "findings": []}
    errs = []
    _mini_validate(good, s, "$", errs, s)
    assert errs == []
    bad = {"status": "done", "analysis": 3, "findings": [{"issue_type": "nope"}]}
    errs = []
    _mini_validate(bad, s, "$", errs, s)
    assert len(errs) >= 3
