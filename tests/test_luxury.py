"""Tests for src/inference.py and src/luxury.py (offline, tiny model, fake data)."""

import csv
import json

import pytest

pytest.importorskip("transformers")

from src import luxury
from tests.test_training import tiny_run  # noqa: F401  (reuse the fixture)


@pytest.fixture
def trained_run(tiny_run):  # noqa: F811
    """A tiny pipeline model trained and saved, as the demo would load it."""
    from src.training import main

    config_path, run_dir = tiny_run
    main(["--config", str(config_path), "--save-model", "--epochs", "1"])
    return run_dir


def test_predictor_returns_aspects_with_offsets(trained_run):
    from src.inference import ABSAPredictor

    predictor = ABSAPredictor.from_checkpoint(trained_run)
    texts = ["The leather is gorgeous.", "", "The stitching is bad."]
    results = predictor.predict_many(texts)
    assert len(results) == 3 and results[1] == []
    for text, aspects in zip(texts, results):
        for a in aspects:
            assert text[a["start"]:a["end"]] == a["aspect"]
            assert a["sentiment"] in {"positive", "negative", "neutral"}
            assert 0.0 <= a["confidence"] <= 1.0
    assert predictor.model_size()["extractor"] > 0


def test_parse_annotation_and_errors():
    assert luxury.parse_annotation("Nice strap, ugly clasp.", "strap=positive; Clasp=negative") == [
        {"term": "strap", "polarity": "positive", "start": 5, "end": 10},
        {"term": "clasp", "polarity": "negative", "start": 17, "end": 22},
    ]
    assert luxury.parse_annotation("I bought it for my wife.", "") == []
    with pytest.raises(ValueError):
        luxury.parse_annotation("Nice strap.", "buckle=positive")
    with pytest.raises(ValueError):
        luxury.parse_annotation("Nice strap.", "strap=great")


def test_prepare_filters_by_price_and_writes_files(tmp_path, monkeypatch):
    meta = [
        {"parent_asin": "A", "price": "$250.00", "title": "Leather bag", "store": "Brand A"},
        {"parent_asin": "B", "price": 20.0, "title": "Cheap socks", "store": "Brand B"},
        {"parent_asin": "C", "price": None, "title": "No price", "store": "Brand C"},
    ]
    reviews = [
        {"parent_asin": "A", "user_id": "u1xxxxxxxx", "timestamp": 1, "rating": 5,
         "text": "The leather is soft and beautiful.<br />The zipper broke after a week."},
        {"parent_asin": "B", "user_id": "u2xxxxxxxx", "timestamp": 2, "rating": 1,
         "text": "These socks are terrible and thin."},
    ]
    monkeypatch.setattr(luxury, "stream_jsonl", lambda name: iter(meta if "meta_" in name else reviews))

    luxury.prepare(tmp_path, min_price=150, max_reviews=100, n_annotate=10, seed=1)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["products_kept"] == 1 and summary["reviews_kept"] == 1 and summary["sentences"] == 2
    with open(tmp_path / "annotation_template.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["aspects"] == ""


def test_evaluate_and_analyze_end_to_end(trained_run, tmp_path):
    labels = tmp_path / "annotation.csv"
    with open(labels, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "sentence", "aspects"])
        writer.writerow(["1", "The leather is gorgeous.", "leather=positive"])
        writer.writerow(["2", "I bought it for my wife.", ""])
    results = luxury.evaluate(trained_run, labels, tmp_path / "eval")
    assert 0.0 <= results["end_to_end"]["f1"] <= 1.0
    assert (tmp_path / "eval" / "luxury_eval_metrics.json").exists()

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sentences.jsonl").write_text(
        "\n".join(json.dumps({"id": str(i), "sentence": s}) for i, s in
                  enumerate(["The leather is gorgeous.", "The strap broke."])))
    luxury.analyze(trained_run, data_dir, tmp_path / "analysis")
    assert (tmp_path / "analysis" / "luxury_aspect_summary.csv").exists()
