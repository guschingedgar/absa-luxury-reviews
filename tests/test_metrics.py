"""Unit tests for src/evaluation.py (required by the brief)."""

import pytest

from src.evaluation import bio_to_spans, extraction_f1, pair_f1, sentiment_scores


def test_bio_to_spans_handles_stray_inside_tag():
    assert bio_to_spans(["I-ASP", "I-ASP", "O"]) == [(0, 2)]
    assert bio_to_spans(["B-ASP", "B-ASP"]) == [(0, 1), (1, 2)]
    assert bio_to_spans(["O", "O"]) == []


def test_extraction_f1_perfect_and_partial():
    gold = [["B-ASP", "I-ASP", "O", "B-ASP"]]
    assert extraction_f1(gold, gold)["f1"] == 1.0
    # predicted only "battery" instead of "battery life": exact match fails
    pred = [["B-ASP", "O", "O", "B-ASP"]]
    scores = extraction_f1(gold, pred)
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)


def test_extraction_f1_no_predictions_is_zero():
    assert extraction_f1([["B-ASP"]], [["O"]])["f1"] == 0.0


def test_sentiment_scores():
    scores = sentiment_scores(["positive", "negative"], ["positive", "positive"])
    assert scores["accuracy"] == pytest.approx(0.5)


def test_pair_f1_needs_span_and_sentiment():
    gold = [{((1, 3), "positive")}]
    assert pair_f1(gold, [{((1, 3), "positive")}])["f1"] == 1.0
    assert pair_f1(gold, [{((1, 3), "negative")}])["f1"] == 0.0
