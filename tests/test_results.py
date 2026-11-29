"""Tests for src/results.py: the learning-rate tuning table."""

import json

from src.results import tuning_table


def test_tuning_table_uses_best_validation_scores(tmp_path):
    for run, scores in {"base": (0.80, 0.70), "lr2": (0.78, 0.72)}.items():
        for seed in (1, 2):
            folder = tmp_path / run / f"seed_{seed}"
            folder.mkdir(parents=True)
            history = {"extractor": [{"val_score": 0.5}, {"val_score": scores[0]}],
                       "classifier": [{"val_score": scores[1]}, {"val_score": 0.1}]}
            (folder / "metrics.json").write_text(json.dumps({"history": history}))
    table = tuning_table(tmp_path, {"3e-5": "base", "2e-5": "lr2"}, seeds=[1, 2])
    assert table.loc["3e-5", "val extraction F1"].startswith("0.8000")
    assert table.loc["2e-5", "val sentiment macro-F1"].startswith("0.7200")
