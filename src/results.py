"""Collect the metrics of all runs into tables, and compare two experiments.

Usage (in a notebook):
    from src.results import load_all_runs, summary_table, compare
    runs = load_all_runs("/content/drive/MyDrive/absa-luxury-reviews/outputs")
    summary_table(runs, test_domain="laptops")
    compare(runs, "pipeline_bert_laptops", "joint_bert_laptops", test_domain="laptops")
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_rel

# Short column name -> where the number is inside metrics.json["test"][domain]
METRICS = {
    "extraction_f1": ("extraction", "f1"),
    "sentiment_acc": ("sentiment", "accuracy"),
    "sentiment_macro_f1": ("sentiment", "macro_f1"),
    "end_to_end_f1": ("end_to_end", "f1"),
}


def load_all_runs(output_dir: str | Path) -> pd.DataFrame:
    """One row per (experiment, seed, test domain), with the 4 main scores."""
    rows = []
    for path in sorted(Path(output_dir).glob("*/seed_*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        for domain, scores in metrics["test"].items():
            row = {"experiment": metrics["run_name"], "seed": metrics["seed"], "test_domain": domain}
            for column, (group, key) in METRICS.items():
                row[column] = scores[group][key]
            row["train_minutes"] = metrics["train_minutes"]
            rows.append(row)
    return pd.DataFrame(rows)


def summary_table(runs: pd.DataFrame, test_domain: str) -> pd.DataFrame:
    """Mean ± standard deviation over seeds, one row per experiment."""
    subset = runs[runs["test_domain"] == test_domain]
    grouped = subset.groupby("experiment")
    table = pd.DataFrame({"seeds": grouped.size()})
    for column in METRICS:
        mean, std = grouped[column].mean(), grouped[column].std()
        table[column] = [f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f}" for m, s in zip(mean, std)]
    return table


def compare(runs: pd.DataFrame, experiment_a: str, experiment_b: str, test_domain: str) -> pd.DataFrame:
    """Paired t-test between two experiments, over the seeds they share.

    "Paired" because seed 13 of A is compared with seed 13 of B, and so on:
    both used the same validation split, so this removes part of the noise.
    A p-value below 0.05 is the usual threshold for "the difference is real".
    """
    subset = runs[runs["test_domain"] == test_domain]
    a = subset[subset["experiment"] == experiment_a].set_index("seed")
    b = subset[subset["experiment"] == experiment_b].set_index("seed")
    seeds = sorted(set(a.index) & set(b.index))
    if len(seeds) < 2:
        raise ValueError(f"Need at least 2 shared seeds, found {len(seeds)}.")

    rows = []
    for column in METRICS:
        difference = b.loc[seeds, column] - a.loc[seeds, column]
        p_value = ttest_rel(b.loc[seeds, column], a.loc[seeds, column]).pvalue
        rows.append({
            "metric": column,
            experiment_a: a.loc[seeds, column].mean(),
            experiment_b: b.loc[seeds, column].mean(),
            "difference (B - A)": difference.mean(),
            "p_value": p_value,
            "significant (p < 0.05)": bool(p_value < 0.05),
        })
    return pd.DataFrame(rows).set_index("metric").round(4)


def tuning_table(output_dir: str | Path, run_names: dict[str, str], seeds: list[int]) -> pd.DataFrame:
    """Learning-rate search: best VALIDATION scores (not test), mean ± std over seeds.

    Args:
        run_names: {label shown in the table: run_name}, e.g. {"3e-5": "pipeline_bert_laptops"}.
    """
    rows = []
    for label, run_name in run_names.items():
        extractor, classifier = [], []
        for seed in seeds:
            path = Path(output_dir) / run_name / f"seed_{seed}" / "metrics.json"
            if not path.exists():
                continue
            history = json.loads(path.read_text(encoding="utf-8"))["history"]
            extractor.append(max(epoch["val_score"] for epoch in history["extractor"]))
            classifier.append(max(epoch["val_score"] for epoch in history["classifier"]))
        if extractor:
            rows.append({
                "learning rate": label,
                "seeds": len(extractor),
                "val extraction F1": f"{pd.Series(extractor).mean():.4f} ± {pd.Series(extractor).std():.4f}",
                "val sentiment macro-F1": f"{pd.Series(classifier).mean():.4f} ± {pd.Series(classifier).std():.4f}",
            })
    return pd.DataFrame(rows).set_index("learning rate")
