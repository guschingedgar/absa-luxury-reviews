"""Out-of-domain test: premium fashion reviews from Amazon Reviews 2023.

Data: the "Amazon_Fashion" category of Amazon Reviews 2023 (Hou et al., 2024,
McAuley Lab, UC San Diego). We keep only reviews of products priced at or above
a threshold (default $150), as a proxy for premium / luxury fashion.

Three commands:

    # 1) Download, filter by price, split reviews into sentences, sample 100 to label
    python -m src.luxury prepare --out data/luxury

    # 2) Run a trained model on every sentence and summarise opinions per aspect
    python -m src.luxury analyze --model-dir <run folder> --data data/luxury --out <folder>

    # 3) Score the model on the hand-labelled sentences
    python -m src.luxury evaluate --model-dir <run folder> --labels data/luxury/annotation.csv

Annotation format (CSV with columns id, sentence, aspects): the `aspects` cell
lists each aspect exactly as written in the sentence, with its polarity:
    leather=positive; stitching=negative
Leave it empty when the sentence has no aspect.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

# Official copy of Amazon Reviews 2023 on the Hugging Face Hub (about 2.5 GB in total)
HF_REPO = "McAuley-Lab/Amazon-Reviews-2023"
META_FILE = "raw/meta_categories/meta_Amazon_Fashion.jsonl"
REVIEWS_FILE = "raw/review_categories/Amazon_Fashion.jsonl"

POLARITIES = ("positive", "negative", "neutral")


# ---------------------------------------------------------------- text helpers


def clean_text(text: str) -> str:
    """Remove HTML line breaks and entities, and squeeze spaces."""
    text = re.sub(r"<br\s*/?>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def split_sentences(text: str) -> list[str]:
    """Split a review into sentences at . ! ? followed by a space.

    >>> split_sentences("Love it! The strap broke though. Sad.")
    ['Love it!', 'The strap broke though.', 'Sad.']
    """
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def parse_price(value: object) -> float | None:
    """Prices come as numbers or strings like "$199.00" or "None"."""
    if value is None:
        return None
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def stream_jsonl(filename: str) -> Iterator[dict]:
    """Download one file of the dataset (cached after the first time) and read it line by line."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, filename, repo_type="dataset")
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


# ---------------------------------------------------------------- 1) prepare


def prepare(out_dir: Path, min_price: float, max_reviews: int, n_annotate: int, seed: int) -> None:
    """Download, filter and sample the premium fashion reviews."""
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading product metadata, keeping products priced >= ${min_price:.0f}...")
    products = {}
    for item in stream_jsonl(META_FILE):
        price = parse_price(item.get("price"))
        if price is not None and price >= min_price:
            products[item["parent_asin"]] = {"title": item.get("title"), "store": item.get("store"), "price": price}
    print(f"  {len(products)} products kept")

    print("Reading reviews of those products...")
    reviews = []
    for review in stream_jsonl(REVIEWS_FILE):
        product = products.get(review["parent_asin"])
        text = clean_text(review.get("text", ""))
        if product and 30 <= len(text) <= 1000:  # skip empty and very long reviews
            reviews.append({
                "review_id": f"{review['parent_asin']}_{review['user_id'][:8]}_{review['timestamp']}",
                "parent_asin": review["parent_asin"],
                "store": product["store"],
                "product_title": product["title"],
                "price": product["price"],
                "rating": review.get("rating"),
                "text": text,
            })
    print(f"  {len(reviews)} reviews found")

    random.Random(seed).shuffle(reviews)
    reviews = reviews[:max_reviews]

    sentences = []
    for review in reviews:
        for k, sentence in enumerate(split_sentences(review["text"])):
            sentences.append({"id": f"{review['review_id']}_{k}", "review_id": review["review_id"],
                              "store": review["store"], "price": review["price"],
                              "rating": review["rating"], "sentence": sentence})

    with open(out_dir / "reviews.jsonl", "w", encoding="utf-8") as f:
        for review in reviews:
            f.write(json.dumps(review, ensure_ascii=False) + "\n")
    with open(out_dir / "sentences.jsonl", "w", encoding="utf-8") as f:
        for sentence in sentences:
            f.write(json.dumps(sentence, ensure_ascii=False) + "\n")

    # Sentences to label by hand: medium length, one per review, so the sample is varied
    candidates, seen_reviews = [], set()
    for sentence in sentences:
        n_words = len(sentence["sentence"].split())
        if 5 <= n_words <= 40 and sentence["review_id"] not in seen_reviews:
            candidates.append(sentence)
            seen_reviews.add(sentence["review_id"])
    to_label = random.Random(seed).sample(candidates, min(n_annotate, len(candidates)))
    with open(out_dir / "annotation_template.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "sentence", "aspects"])
        for sentence in to_label:
            writer.writerow([sentence["id"], sentence["sentence"], ""])

    stores = Counter(r["store"] for r in reviews).most_common(10)
    prices = sorted(r["price"] for r in reviews)
    summary = {
        "min_price": min_price,
        "products_kept": len(products),
        "reviews_kept": len(reviews),
        "sentences": len(sentences),
        "median_price": prices[len(prices) // 2] if prices else None,
        "top_stores": stores,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\n{len(to_label)} sentences to label written to {out_dir / 'annotation_template.csv'}")


# ---------------------------------------------------------------- 2) analyze


def normalize_aspect(aspect: str) -> str:
    """Group spellings of the same aspect: lowercase, simple plural -> singular.

    >>> normalize_aspect("Straps")
    'strap'
    """
    word = aspect.lower().strip()
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def analyze(model_dir: Path, data_dir: Path, out_dir: Path) -> None:
    """Predict aspects for every sentence and count opinions per aspect."""
    from src.inference import ABSAPredictor

    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = ABSAPredictor.from_checkpoint(model_dir)
    sentences = [json.loads(line) for line in open(data_dir / "sentences.jsonl", encoding="utf-8")]
    print(f"Predicting {len(sentences)} sentences...")
    predictions = predictor.predict_many([s["sentence"] for s in sentences])

    counts = defaultdict(Counter)
    with open(out_dir / "luxury_predictions.jsonl", "w", encoding="utf-8") as f:
        for sentence, aspects in zip(sentences, predictions):
            f.write(json.dumps({**sentence, "aspects": aspects}, ensure_ascii=False) + "\n")
            for aspect in aspects:
                counts[normalize_aspect(aspect["aspect"])][aspect["sentiment"]] += 1

    with open(out_dir / "luxury_aspect_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["aspect", "mentions", "positive", "negative", "neutral", "share_positive"])
        for aspect, c in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
            total = sum(c.values())
            writer.writerow([aspect, total, c["positive"], c["negative"], c["neutral"], round(c["positive"] / total, 3)])

    n_with = sum(1 for aspects in predictions if aspects)
    print(f"Sentences with at least one aspect: {n_with} / {len(sentences)}")
    print(f"Distinct aspects: {len(counts)}. Results in {out_dir}")


# ---------------------------------------------------------------- 3) evaluate


def parse_annotation(sentence: str, cell: str) -> list[dict]:
    """Turn "leather=positive; stitching=negative" into aspects with character offsets.

    Each aspect must appear exactly in the sentence (case-insensitive); the
    first occurrence is used.

    >>> parse_annotation("The leather is soft.", "leather=positive")
    [{'term': 'leather', 'polarity': 'positive', 'start': 4, 'end': 11}]
    """
    aspects = []
    for part in (cell or "").split(";"):
        if not part.strip():
            continue
        term, _, polarity = part.rpartition("=")
        term, polarity = term.strip(), polarity.strip().lower()
        if polarity not in POLARITIES:
            raise ValueError(f"Unknown polarity '{polarity}' in: {part!r}")
        start = sentence.lower().find(term.lower())
        if start < 0:
            raise ValueError(f"Aspect '{term}' not found in sentence: {sentence!r}")
        aspects.append({"term": sentence[start : start + len(term)], "polarity": polarity,
                        "start": start, "end": start + len(term)})
    return aspects


def load_annotations(path: Path) -> tuple[list[dict], list[dict]]:
    """Read the labelled CSV into the same ATE / ASC formats as SemEval."""
    from src.preprocessing import Aspect, Sentence, to_asc_examples, to_ate_examples

    sentences = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aspects = [Aspect(a["term"], a["polarity"], a["start"], a["end"])
                       for a in parse_annotation(row["sentence"], row["aspects"])]
            sentences.append(Sentence(row["id"], row["sentence"], aspects))
    return to_ate_examples(sentences), to_asc_examples(sentences)


def evaluate(model_dir: Path, labels: Path, out_dir: Path | None) -> dict:
    """Score a trained pipeline on the hand-labelled luxury sentences."""
    from src.inference import ABSAPredictor
    from src.training import evaluate_pipeline

    predictor = ABSAPredictor.from_checkpoint(model_dir)
    ate, asc = load_annotations(labels)
    results, rows = evaluate_pipeline(
        (predictor.extractor, predictor.classifier), ate, asc,
        predictor.tokenizer, predictor.device, predictor.max_length,
    )
    print(f"{len(ate)} labelled sentences, {len(asc)} aspects")
    print(f"Extraction F1 {results['extraction']['f1']:.4f} | "
          f"sentiment acc {results['sentiment']['accuracy']:.4f} | "
          f"end-to-end F1 {results['end_to_end']['f1']:.4f}")
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "luxury_eval_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        with open(out_dir / "luxury_eval_predictions.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return results


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Premium fashion reviews: prepare, analyze, evaluate")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare")
    p.add_argument("--out", default="data/luxury")
    p.add_argument("--min-price", type=float, default=150.0)
    p.add_argument("--max-reviews", type=int, default=3000)
    p.add_argument("--n-annotate", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)

    a = commands.add_parser("analyze")
    a.add_argument("--model-dir", required=True)
    a.add_argument("--data", default="data/luxury")
    a.add_argument("--out", required=True)

    e = commands.add_parser("evaluate")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--labels", default="data/luxury/annotation.csv")
    e.add_argument("--out")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(Path(args.out), args.min_price, args.max_reviews, args.n_annotate, args.seed)
    elif args.command == "analyze":
        analyze(Path(args.model_dir), Path(args.data), Path(args.out))
    else:
        evaluate(Path(args.model_dir), Path(args.labels), Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
