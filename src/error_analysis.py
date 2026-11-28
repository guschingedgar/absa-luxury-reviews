"""Error analysis: collect the final model's mistakes, categorise them, count them.

Two commands:

    # 1) Export a sample of individual errors, each with a draft category, to review by hand
    python -m src.error_analysis export --run-dir <final model run folder> \\
        --fashion <luxury_eval_predictions.jsonl> --out errors_to_review.csv

    # 2) After review: counts per category and domain, a chart, and examples for the report
    python -m src.error_analysis summarize --reviewed data/errors/errors_reviewed.csv --out docs/error_analysis

One sentence can contain several errors, so a wrong sentence is split into
individual errors by comparing its correct and predicted (aspect, sentiment) pairs:
    boundary   predicted aspect overlaps a correct one but with more or fewer words
    wrong      right aspect, wrong sentiment
    missed     correct aspect not found at all
    extra      predicted aspect that is not in the answer key
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

# Draft categories (the reviewer can change any of them, and add "Debatable answer key")
CATEGORIES = [
    "Boundary: too many or too few words",
    "Missed: multi-word or rare term",
    "Missed: verb or action",
    "Missed: other",
    "Extra: product name, not a feature",
    "Extra: verb or action",
    "Extra: word that is not judged",
    "Sentiment: negation or contrast",
    "Sentiment: neutral confused with an opinion",
    "Sentiment: other (sarcasm, subtle wording)",
    "Debatable answer key",
]

# Words that name the whole product rather than one of its features
PRODUCT_WORDS = {
    "earring", "earrings", "ring", "rings", "dress", "bag", "handbag", "purse", "watch", "watches",
    "necklace", "bracelet", "jacket", "coat", "shoe", "shoes", "boot", "boots", "sandal", "sandals",
    "glasses", "sunglasses", "umbrella", "wallet", "item", "product", "laptop", "computer",
    "notebook", "machine", "macbook", "pc",
}
# Common verbs used as aspects in SemEval ("works", "use", "set up")
VERB_WORDS = {
    "works", "work", "working", "use", "used", "using", "runs", "run", "running", "wear", "wearing",
    "holds", "hold", "assemble", "assembling", "set", "setup", "set up", "fits", "fit", "boot",
    "boots up", "start", "starts", "load", "loads", "handle", "handles", "charge", "charging",
}
NEGATION = re.compile(r"\b(not|no|never|n't|nothing|hardly|barely)\b|n't", re.IGNORECASE)
CONTRAST = re.compile(r"\b(but|although|though|however|yet|except)\b", re.IGNORECASE)


# ---------------------------------------------------------------- splitting and drafting


def split_errors(row: dict) -> list[dict]:
    """Turn one wrong sentence into its individual errors (see the module docstring)."""
    gold = {aspect: polarity for aspect, polarity in row["gold"]}
    predicted = {aspect: polarity for aspect, polarity in row["predicted"]}
    errors, used_gold, used_pred = [], set(), set()

    # Same aspect, different sentiment
    for aspect in gold.keys() & predicted.keys():
        if gold[aspect] != predicted[aspect]:
            errors.append({"error_type": "wrong", "gold": f"{aspect}={gold[aspect]}",
                           "predicted": f"{aspect}={predicted[aspect]}"})
        used_gold.add(aspect)
        used_pred.add(aspect)

    # Overlapping but different words: a boundary error
    for g in gold.keys() - used_gold:
        for p in predicted.keys() - used_pred:
            g_words, p_words = set(g.lower().split()), set(p.lower().split())
            if g_words & p_words:
                errors.append({"error_type": "boundary", "gold": f"{g}={gold[g]}", "predicted": f"{p}={predicted[p]}"})
                used_gold.add(g)
                used_pred.add(p)
                break

    errors += [{"error_type": "missed", "gold": f"{g}={gold[g]}", "predicted": ""} for g in gold.keys() - used_gold]
    errors += [{"error_type": "extra", "gold": "", "predicted": f"{p}={predicted[p]}"} for p in predicted.keys() - used_pred]
    return errors


def draft_category(error: dict, sentence: str) -> str:
    """A first guess at the category, from simple rules. The reviewer decides."""
    kind = error["error_type"]
    gold_aspect = error["gold"].rsplit("=", 1)[0].lower()
    pred_aspect = error["predicted"].rsplit("=", 1)[0].lower()

    if kind == "boundary":
        return CATEGORIES[0]
    if kind == "missed":
        if gold_aspect in VERB_WORDS:
            return CATEGORIES[2]
        if len(gold_aspect.split()) > 1:
            return CATEGORIES[1]
        return CATEGORIES[3]
    if kind == "extra":
        if pred_aspect in PRODUCT_WORDS:
            return CATEGORIES[4]
        if pred_aspect in VERB_WORDS:
            return CATEGORIES[5]
        return CATEGORIES[6]
    # Wrong sentiment
    gold_polarity = error["gold"].rsplit("=", 1)[1]
    pred_polarity = error["predicted"].rsplit("=", 1)[1]
    if NEGATION.search(sentence) or CONTRAST.search(sentence):
        return CATEGORIES[7]
    if "neutral" in (gold_polarity, pred_polarity):
        return CATEGORIES[8]
    return CATEGORIES[9]


def load_rows(path: Path) -> list[dict]:
    """Read a predictions_<domain>.jsonl or luxury_eval_predictions.jsonl file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_errors(rows: list[dict], domain: str) -> list[dict]:
    """All individual errors of one domain, with their sentence and draft category."""
    errors = []
    for row in rows:
        if row["correct"]:
            continue
        for k, error in enumerate(split_errors(row)):
            draft = draft_category(error, row["text"])
            row_id = row["id"] if str(row["id"]).startswith(domain) else f"{domain}:{row['id']}"
            errors.append({"error_id": f"{row_id}:{k}", "domain": domain, "sentence": row["text"],
                           **error, "draft_category": draft, "category": draft, "comment": ""})
    return errors


# ---------------------------------------------------------------- 1) export


def export(run_dir: Path, fashion: Path, out: Path, per_domain: int, seed: int) -> None:
    """Sample errors from each test set and write them to a CSV to review."""
    sources = {
        "laptops": run_dir / "predictions_laptops.jsonl",
        "restaurants": run_dir / "predictions_restaurants.jsonl",
        "premium fashion": fashion,
    }
    sample = []
    for domain, path in sources.items():
        errors = collect_errors(load_rows(path), domain)
        chosen = errors if domain == "premium fashion" else random.Random(seed).sample(errors, min(per_domain, len(errors)))
        print(f"{domain}: {len(errors)} errors in total, {len(chosen)} kept")
        sample += chosen

    out.parent.mkdir(parents=True, exist_ok=True)
    columns = ["error_id", "domain", "sentence", "error_type", "gold", "predicted", "draft_category", "category", "comment"]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sample)  # columns reviewed_by / comment are added during review
    print(f"{len(sample)} errors written to {out}")
    print("Draft categories:", Counter(e["draft_category"] for e in sample).most_common())


# ---------------------------------------------------------------- 2) summarize


def summarize(reviewed: Path, out_dir: Path) -> None:
    """Counts per category and domain, a chart, and two examples per category."""
    import pandas as pd

    errors = pd.read_csv(reviewed, keep_default_na=False)
    if "reviewed_by" not in errors.columns:
        errors["reviewed_by"] = ""
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pd.crosstab(errors["category"], errors["domain"], margins=True, margins_name="total")
    table = table.sort_values("total", ascending=False)
    table.to_csv(out_dir / "error_counts.csv")

    changed = int((errors["category"] != errors["draft_category"]).sum())
    by_whom = errors.loc[errors["category"] != errors["draft_category"], "reviewed_by"].replace("", "unknown")
    who = ", ".join(f"{count} by {name}" for name, count in by_whom.value_counts().items()) or "none"
    lines = [f"# Error analysis ({len(errors)} errors, final model)", "",
             f"Draft categories (simple rules) changed in review: {changed} of {len(errors)} ({who}).",
             _author_check(errors), "",
             table.to_markdown(), "", "## Examples", ""]
    for category, group in errors.groupby("category"):
        lines.append(f"### {category} ({len(group)})")
        for row in group.head(2).itertuples():
            lines.append(f"- *{row.sentence}*  correct: `{row.gold or '-'}`, predicted: `{row.predicted or '-'}`")
        lines.append("")
    (out_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    _chart(table.drop(index="total").drop(columns="total"), out_dir / "error_categories.png")
    print(table)
    print(f"\nWritten to {out_dir}: error_counts.csv, error_analysis.md, error_categories.png")


def _author_check(errors) -> str:
    """One line saying whether the author checked the changed categories."""
    if "checked_by_author" not in errors.columns or not (errors["checked_by_author"] != "").any():
        return "The changed categories have not been checked by the author yet."
    answers = errors.loc[errors["checked_by_author"] != "", "checked_by_author"]
    agreed = int((answers == "yes").sum())
    return f"The author checked the {len(answers)} changed categories and agreed with {agreed}."


def _chart(counts, path: Path) -> None:
    """Horizontal stacked bars: errors per category, split by test set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    colors = {"laptops": "#257de0", "restaurants": "#f47230", "premium fashion": "#6a4ce2"}
    figure, axis = plt.subplots(figsize=(8, 0.45 * len(counts) + 1.2))
    left = None
    for domain in [d for d in colors if d in counts.columns]:
        axis.barh(counts.index, counts[domain], left=left, color=colors[domain], label=domain,
                  edgecolor="white", linewidth=2)
        left = counts[domain] if left is None else left + counts[domain]
    axis.set_xlabel("number of errors")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=200)


# ---------------------------------------------------------------- command line


def main(argv=None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Error analysis of the final model")
    commands = parser.add_subparsers(dest="command", required=True)

    e = commands.add_parser("export")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--fashion", required=True, help="luxury_eval_predictions.jsonl")
    e.add_argument("--out", default="errors_to_review.csv")
    e.add_argument("--per-domain", type=int, default=45)
    e.add_argument("--seed", type=int, default=42)

    s = commands.add_parser("summarize")
    s.add_argument("--reviewed", required=True)
    s.add_argument("--out", default="docs/error_analysis")

    args = parser.parse_args(argv)
    if args.command == "export":
        export(Path(args.run_dir), Path(args.fashion), Path(args.out), args.per_domain, args.seed)
    else:
        summarize(Path(args.reviewed), Path(args.out))


if __name__ == "__main__":
    main()
