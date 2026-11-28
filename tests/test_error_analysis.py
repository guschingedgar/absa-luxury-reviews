"""Tests for src/error_analysis.py."""

import json

from src.error_analysis import CATEGORIES, collect_errors, draft_category, export, split_errors, summarize


def test_split_errors_finds_each_kind():
    row = {"gold": [["battery life", "positive"], ["screen", "negative"], ["keyboard", "neutral"]],
           "predicted": [["battery", "positive"], ["screen", "positive"], ["laptop", "positive"]]}
    kinds = sorted(e["error_type"] for e in split_errors(row))
    assert kinds == ["boundary", "extra", "missed", "wrong"]


def test_draft_categories():
    s = "The strap is not great."
    assert draft_category({"error_type": "extra", "gold": "", "predicted": "earrings=positive"}, s) == CATEGORIES[4]
    assert draft_category({"error_type": "missed", "gold": "works=positive", "predicted": ""}, s) == CATEGORIES[2]
    assert draft_category({"error_type": "missed", "gold": "battery life=positive", "predicted": ""}, s) == CATEGORIES[1]
    assert draft_category({"error_type": "wrong", "gold": "strap=negative", "predicted": "strap=positive"}, s) == CATEGORIES[7]
    assert draft_category({"error_type": "wrong", "gold": "box=neutral", "predicted": "box=positive"},
                          "The box arrived.") == CATEGORIES[8]


def test_correct_sentences_give_no_errors():
    rows = [{"id": "1", "text": "Fine.", "gold": [], "predicted": [], "correct": True}]
    assert collect_errors(rows, "laptops") == []


def test_export_and_summarize(tmp_path):
    rows = [{"id": str(i), "text": "The dial is nice but the strap is not.", "correct": False,
             "gold": [["dial", "positive"], ["strap", "negative"]], "predicted": [["dial", "positive"], ["watch", "positive"]]}
            for i in range(3)]
    run = tmp_path / "run"
    run.mkdir()
    for name in ["predictions_laptops.jsonl", "predictions_restaurants.jsonl"]:
        (run / name).write_text("\n".join(json.dumps(r) for r in rows))
    fashion = tmp_path / "fashion.jsonl"
    fashion.write_text("\n".join(json.dumps(r) for r in rows))

    out = tmp_path / "errors.csv"
    export(run, fashion, out, per_domain=2, seed=1)
    lines = out.read_text().splitlines()
    assert len(lines) == 1 + 2 * 2 + 3 * 2  # header + 2 errors x 2 sampled per domain... fashion keeps all

    summarize(out, tmp_path / "summary")
    assert (tmp_path / "summary" / "error_counts.csv").exists()
    assert (tmp_path / "summary" / "error_categories.png").exists()
    assert "Error analysis" in (tmp_path / "summary" / "error_analysis.md").read_text()
