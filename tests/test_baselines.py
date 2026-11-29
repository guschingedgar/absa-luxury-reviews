"""Tests for the dictionary baseline."""

from src.baselines import DictionaryBaseline


def test_longest_match_and_majority():
    ate = [{"tokens": ["The", "battery", "life", "is", "good"], "tags": ["O", "B-ASP", "I-ASP", "O", "O"]},
           {"tokens": ["Nice", "battery"], "tags": ["O", "B-ASP"]}]
    asc = [{"label": "positive"}, {"label": "positive"}, {"label": "negative"}]
    baseline = DictionaryBaseline(ate, asc)
    assert baseline.majority == "positive"
    assert baseline.tag(["Battery", "life", "and", "battery"]) == ["B-ASP", "I-ASP", "O", "B-ASP"]
