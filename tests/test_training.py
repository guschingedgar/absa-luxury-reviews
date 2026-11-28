"""End-to-end check of src/training.py on toy data with a tiny local BERT.

This does not test whether the model is GOOD (that needs the real BERT on a
GPU), only that one full run goes through without errors and writes its files.
"""

import json

import pytest
import yaml

pytest.importorskip("transformers")

from src.preprocessing import Aspect, Sentence, to_asc_examples, to_ate_examples

SENTENCES = [
    Sentence("1", "The leather is gorgeous.", [Aspect("leather", "positive", 4, 11)]),
    Sentence("2", "The stitching is bad.", [Aspect("stitching", "negative", 4, 13)]),
    Sentence("3", "The monogram canvas is fine.", [Aspect("monogram canvas", "neutral", 4, 19)]),
    Sentence("4", "It is gorgeous.", []),
]


def _write_jsonl(rows, path):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


@pytest.fixture
def tiny_run(tmp_path, tiny_tokenizer, tiny_config):
    """Create a tiny model folder, toy data files and a config pointing to them."""
    from transformers import BertModel

    model_dir = tmp_path / "tiny-bert"
    BertModel(tiny_config).save_pretrained(model_dir)
    tiny_tokenizer.save_pretrained(model_dir)

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    for domain in ["laptops", "restaurants"]:
        for split in ["train", "test"]:
            _write_jsonl(to_ate_examples(SENTENCES), data_dir / f"{domain}_{split}_ate.jsonl")
            _write_jsonl(to_asc_examples(SENTENCES), data_dir / f"{domain}_{split}_asc.jsonl")

    config = {
        "run_name": "smoke",
        "seed": 1,
        "data": {"domains": ["laptops"], "processed_dir": str(data_dir), "val_fraction": 0.25, "max_length": 32},
        "model": {"type": "pipeline", "encoder": str(model_dir), "dropout": 0.1},
        "training": {"epochs": 2, "batch_size": 2, "learning_rate": 1e-3, "weight_decay": 0.01,
                     "warmup_ratio": 0.1, "output_dir": str(tmp_path / "outputs")},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path, tmp_path / "outputs" / "smoke" / "seed_1"


def test_full_run_writes_metrics_and_predictions(tiny_run):
    from src.training import main

    config_path, run_dir = tiny_run
    metrics = main(["--config", str(config_path), "--save-model"])

    assert set(metrics["test"]) == {"laptops", "restaurants"}
    for scores in metrics["test"]["laptops"].values():
        assert all(0.0 <= value <= 1.0 for value in scores.values())
    assert len(metrics["history"]["extractor"]) == 2
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "extractor.pt").exists()
    rows = [json.loads(line) for line in (run_dir / "predictions_laptops.jsonl").read_text().splitlines()]
    assert len(rows) == len(SENTENCES)
    assert rows[0]["gold"] == [["leather", "positive"]]


def test_joint_full_run(tiny_run):
    from src.training import main

    config_path, run_dir = tiny_run
    config = yaml.safe_load(config_path.read_text())
    config["model"]["type"] = "joint"
    config["model"]["joint_sentiment_weight"] = 1.0
    config_path.write_text(yaml.safe_dump(config))

    metrics = main(["--config", str(config_path), "--save-model"])
    assert set(metrics["history"]) == {"joint"}
    assert 0.0 <= metrics["test"]["laptops"]["end_to_end"]["f1"] <= 1.0
    assert (run_dir / "joint.pt").exists()


def test_char_to_word_span():
    from src.training import char_to_word_span

    assert char_to_word_span("The monogram canvas is fine.", 4, 19) == (1, 3)


def test_runner_skips_finished_runs_and_results_summary(tiny_run, capsys):
    from src.results import compare, load_all_runs, summary_table
    from src.run_experiments import main as run_all

    config_path, run_dir = tiny_run
    output_dir = run_dir.parents[1]
    run_all(["--configs", str(config_path), "--seeds", "1", "2", "--output-dir", str(output_dir)])
    assert (output_dir / "smoke" / "seed_2" / "metrics.json").exists()

    capsys.readouterr()
    run_all(["--configs", str(config_path), "--seeds", "1", "2", "--output-dir", str(output_dir)])
    assert "2 already done, 0 to do" in capsys.readouterr().out

    runs = load_all_runs(output_dir)
    assert len(runs) == 4  # 2 seeds x 2 test domains
    assert summary_table(runs, "laptops").loc["smoke", "seeds"] == 2
    table = compare(runs, "smoke", "smoke", "laptops")
    assert set(table.index) == {"extraction_f1", "sentiment_acc", "sentiment_macro_f1", "end_to_end_f1"}
