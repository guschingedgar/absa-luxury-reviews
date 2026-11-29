"""Simple non-neural baseline: a dictionary of aspect terms + the most common sentiment.

How it works:
1. Aspect extraction: collect every aspect term seen in the training data
   (lowercased). In a new sentence, mark the longest dictionary match at each
   position ("battery life" wins over "battery").
2. Sentiment: always predict the most frequent polarity of the training aspects.

It shows how much of the task can be solved by memorising frequent aspect words,
and so what BERT adds on top.

Usage:
    python -m src.baselines --train laptops
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.evaluation import bio_to_spans
from src.training import load_domains, score_predictions

PROCESSED_DIR = "data/processed"


class DictionaryBaseline:
    """Aspect dictionary from training sentences, plus the majority sentiment."""

    def __init__(self, ate_train: list[dict], asc_train: list[dict]) -> None:
        # Every training aspect, as a tuple of lowercased words: ("battery", "life")
        self.terms = set()
        for ex in ate_train:
            for start, end in bio_to_spans(ex["tags"]):
                self.terms.add(tuple(word.lower() for word in ex["tokens"][start:end]))
        self.longest = max((len(t) for t in self.terms), default=1)
        self.majority = Counter(ex["label"] for ex in asc_train).most_common(1)[0][0]

    def tag(self, tokens: list[str]) -> list[str]:
        """BIO tags by greedy longest match against the dictionary."""
        words = [w.lower() for w in tokens]
        tags, i = ["O"] * len(words), 0
        while i < len(words):
            for length in range(min(self.longest, len(words) - i), 0, -1):
                if tuple(words[i : i + length]) in self.terms:
                    tags[i] = "B-ASP"
                    for k in range(i + 1, i + length):
                        tags[k] = "I-ASP"
                    i += length
                    break
            else:
                i += 1
        return tags

    def evaluate(self, ate: list[dict], asc: list[dict]) -> dict:
        """The same 3 metrics as the neural models."""
        pred_tags = [self.tag(ex["tokens"]) for ex in ate]
        pred_pairs = {ex["id"]: {(span, self.majority) for span in bio_to_spans(tags)}
                      for ex, tags in zip(ate, pred_tags)}
        gold_polarities = [ex["label"] for ex in asc]
        results, _ = score_predictions(ate, asc, pred_tags, gold_polarities,
                                       [self.majority] * len(asc), pred_pairs)
        return results


def main(argv=None) -> dict:
    """Train the baseline on one or more domains and score it on every test set."""
    parser = argparse.ArgumentParser(description="Dictionary + majority-sentiment baseline")
    parser.add_argument("--train", nargs="+", default=["laptops"])
    parser.add_argument("--fashion-labels", default="data/luxury/annotation.csv")
    parser.add_argument("--out", default="docs/baseline_dictionary.json")
    args = parser.parse_args(argv)

    baseline = DictionaryBaseline(load_domains(PROCESSED_DIR, args.train, "train", "ate"),
                                  load_domains(PROCESSED_DIR, args.train, "train", "asc"))
    print(f"Dictionary: {len(baseline.terms)} aspect terms | majority sentiment: {baseline.majority}")

    results = {}
    for domain in ["laptops", "restaurants"]:
        results[domain] = baseline.evaluate(load_domains(PROCESSED_DIR, [domain], "test", "ate"),
                                            load_domains(PROCESSED_DIR, [domain], "test", "asc"))
    if Path(args.fashion_labels).exists():
        from src.luxury import load_annotations

        results["fashion"] = baseline.evaluate(*load_annotations(Path(args.fashion_labels)))

    for domain, r in results.items():
        print(f"{domain:12s} extraction F1 {r['extraction']['f1']:.4f} | sentiment acc "
              f"{r['sentiment']['accuracy']:.4f} | end-to-end F1 {r['end_to_end']['f1']:.4f}")
    Path(args.out).write_text(json.dumps({"train": args.train, "terms": len(baseline.terms),
                                          "majority": baseline.majority, "test": results}, indent=2))
    return results


if __name__ == "__main__":
    main()
