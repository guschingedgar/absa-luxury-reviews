"""Train and evaluate the pipeline model (highlighter + judge).

What one run does:
1. Load the training sentences and keep 10% aside as a validation set.
2. Train the highlighter (AspectExtractor), keep its best epoch on validation.
3. Train the judge (AspectSentimentClassifier), keep its best epoch on validation.
4. Test both on the untouched test set of each domain, with the 3 metrics.
5. Save metrics.json (scores + training history) and predictions.jsonl
   (every test sentence with gold and predicted aspects, for the error analysis).

Usage:
    python -m src.training --config configs/config.yaml
    python -m src.training --config configs/config.yaml --seed 13 --save-model
    python -m src.training --config configs/config.yaml --limit 64 --epochs 1   # quick check
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from models.baseline import AspectExtractor, AspectSentimentClassifier
from models.utils import count_parameters, get_device, set_seed
from src.data import (
    BIO2ID,
    IGNORE,
    POL2ID,
    ExtractionDataset,
    SentimentDataset,
    first_piece_positions,
    load_jsonl,
    pad_batch,
)
from src.evaluation import bio_to_spans, extraction_f1, pair_f1, sentiment_scores
from src.preprocessing import tokenize_with_offsets

# Reverse dictionaries: label number -> label name
ID2BIO = {i: label for label, i in BIO2ID.items()}
ID2POL = {i: label for label, i in POL2ID.items()}

Span = tuple[int, int]


# ---------------------------------------------------------------- data loading


def load_config(path: str | Path) -> dict:
    """Read the YAML config file into a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_domains(processed_dir: str, domains: list[str], split: str, task: str) -> list[dict]:
    """Load and combine the processed files of several domains.

    Sentence ids are prefixed with the domain ("laptops:2339"), because the two
    original datasets reuse the same id numbers.

    Args:
        task: "ate" (aspect extraction) or "asc" (aspect sentiment).
    """
    examples = []
    for domain in domains:
        for ex in load_jsonl(Path(processed_dir) / f"{domain}_{split}_{task}.jsonl"):
            ex["id"] = f"{domain}:{ex['id']}"
            examples.append(ex)
    return examples


def sentence_id(asc_example: dict) -> str:
    """The sentence an aspect example comes from ("laptops:2339_1" -> "laptops:2339")."""
    return asc_example["id"].rsplit("_", 1)[0]


def split_train_val(
    ate: list[dict], asc: list[dict], val_fraction: float, seed: int
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Hold out a fraction of the training SENTENCES for validation.

    We split by sentence, so an aspect example never ends up in validation while
    another aspect of the same sentence is in training (that would be cheating).
    """
    ids = [ex["id"] for ex in ate]
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: int(len(ids) * val_fraction)])

    ate_train = [ex for ex in ate if ex["id"] not in val_ids]
    ate_val = [ex for ex in ate if ex["id"] in val_ids]
    asc_train = [ex for ex in asc if sentence_id(ex) not in val_ids]
    asc_val = [ex for ex in asc if sentence_id(ex) in val_ids]
    return ate_train, ate_val, asc_train, asc_val


# ---------------------------------------------------------------- training


def train_model(model, train_dataset, evaluate_fn, cfg: dict, device, pad_token_id: int):
    """Generic training loop, used for both the highlighter and the judge.

    After each epoch, `evaluate_fn(model)` returns a validation score (higher is
    better). We keep a copy of the weights from the best epoch and reload them
    at the end, so a model that got worse in the last epochs is not kept.

    Returns:
        The model with its best weights, and the per-epoch history.
    """
    settings = cfg["training"]
    loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: pad_batch(batch, pad_token_id),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    # The learning rate rises during the first 10% of steps (warmup), then goes down to 0
    total_steps = len(loader) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(settings["warmup_ratio"] * total_steps), total_steps
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)  # positions marked -100 are not graded

    model.to(device)
    best_score, best_weights, history = -1.0, None, []

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"])
            # Flatten so the same line works for both models:
            # highlighter (batch, pieces, 3) -> (batch*pieces, 3); judge (batch, 3) stays as is
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), batch["labels"].reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge jumps
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        score = evaluate_fn(model)
        history.append({"epoch": epoch, "train_loss": total_loss / len(loader), "val_score": score})
        print(f"  epoch {epoch}: train loss {total_loss / len(loader):.4f} | validation {score:.4f}")

        if score > best_score:
            best_score = score
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, history


# ---------------------------------------------------------------- prediction


@torch.no_grad()
def predict_tags(model, examples, tokenizer, device, max_length: int, batch_size: int = 32):
    """Predict one BIO tag per WORD for each sentence.

    The model gives a label for every piece; we read it on the first piece of
    each word only (the same rule used for training).
    """
    dataset = ExtractionDataset(examples, tokenizer, max_length)
    model.eval()
    predictions = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        batch = pad_batch([dataset[i] for i in indices], tokenizer.pad_token_id)
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        best_labels = logits.argmax(dim=-1).cpu()

        for row, i in enumerate(indices):
            positions = first_piece_positions(dataset.encodings.word_ids(i))
            tags = [ID2BIO[best_labels[row, p].item()] for p in positions]
            # Words cut off because the sentence was too long get "O"
            tags += ["O"] * (len(examples[i]["tokens"]) - len(tags))
            predictions.append(tags)
    return predictions


@torch.no_grad()
def predict_polarities(model, examples, tokenizer, device, max_length: int, batch_size: int = 32):
    """Predict positive / negative / neutral for each (sentence, aspect) example."""
    if not examples:
        return []
    dataset = SentimentDataset(examples, tokenizer, max_length)
    model.eval()
    predictions = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        batch = pad_batch([dataset[i] for i in indices], tokenizer.pad_token_id)
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        predictions += [ID2POL[label] for label in logits.argmax(dim=-1).tolist()]
    return predictions


# ---------------------------------------------------------------- evaluation


def char_to_word_span(text: str, start: int, end: int) -> Span:
    """Convert a character span into a word span (start word, end word exclusive)."""
    words = tokenize_with_offsets(text)
    inside = [i for i, (_, s, e) in enumerate(words) if s < end and e > start]
    return inside[0], inside[-1] + 1


def evaluate_pipeline(extractor, classifier, ate, asc, tokenizer, device, max_length):
    """Score the full pipeline on a test set.

    Returns:
        results: the 3 metrics (extraction, sentiment with gold aspects, end-to-end).
        rows: one row per sentence with gold and predicted aspects (for error analysis).
    """
    # 1) Highlighter alone
    pred_tags = predict_tags(extractor, ate, tokenizer, device, max_length)
    results = {"extraction": extraction_f1([ex["tags"] for ex in ate], pred_tags)}

    # 2) Judge alone, given the correct aspects
    gold_polarities = [ex["label"] for ex in asc]
    pred_polarities = predict_polarities(classifier, asc, tokenizer, device, max_length)
    results["sentiment"] = sentiment_scores(gold_polarities, pred_polarities)

    # 3) Full pipeline: the judge rates the aspects the highlighter found
    found = []
    for ex, tags in zip(ate, pred_tags):
        words = tokenize_with_offsets(ex["text"])
        for start, end in bio_to_spans(tags):
            aspect_text = ex["text"][words[start][1] : words[end - 1][2]]
            found.append({"sentence": ex["id"], "span": (start, end), "text": ex["text"], "aspect": aspect_text})
    found_polarities = predict_polarities(classifier, found, tokenizer, device, max_length)

    gold_pairs = {ex["id"]: set() for ex in ate}
    for ex in asc:
        span = char_to_word_span(ex["text"], ex["start"], ex["end"])
        gold_pairs[sentence_id(ex)].add((span, ex["label"]))

    pred_pairs = {ex["id"]: set() for ex in ate}
    for item, polarity in zip(found, found_polarities):
        pred_pairs[item["sentence"]].add((item["span"], polarity))

    ids = [ex["id"] for ex in ate]
    results["end_to_end"] = pair_f1([gold_pairs[i] for i in ids], [pred_pairs[i] for i in ids])

    # Rows for the error analysis: readable aspect words instead of word numbers
    rows = []
    for ex in ate:
        def readable(pairs):
            return sorted((" ".join(ex["tokens"][s:e]), polarity) for (s, e), polarity in pairs)

        rows.append({
            "id": ex["id"],
            "text": ex["text"],
            "gold": readable(gold_pairs[ex["id"]]),
            "predicted": readable(pred_pairs[ex["id"]]),
            "correct": gold_pairs[ex["id"]] == pred_pairs[ex["id"]],
        })
    return results, rows


# ---------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options. Anything not given here comes from the config file."""
    parser = argparse.ArgumentParser(description="Train and evaluate the ABSA pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--seed", type=int, help="overrides the seed in the config")
    parser.add_argument("--epochs", type=int, help="overrides the number of epochs")
    parser.add_argument("--output-dir", help="overrides the output folder (e.g. on Google Drive)")
    parser.add_argument("--limit", type=int, help="use only N training sentences (quick check)")
    parser.add_argument("--save-model", action="store_true", help="save the trained weights")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    """Run one full experiment and return its metrics."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir
    if cfg["model"]["type"] != "pipeline":
        raise NotImplementedError("Only the pipeline model exists for now (joint model: week 2).")

    seed, data_cfg, max_length = cfg["seed"], cfg["data"], cfg["data"]["max_length"]
    set_seed(seed)
    device = get_device()
    run_dir = Path(cfg["training"]["output_dir"]) / cfg["run_name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {run_dir} | device: {device}")

    # --- Data
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["encoder"])
    ate = load_domains(data_cfg["processed_dir"], data_cfg["domains"], "train", "ate")
    asc = load_domains(data_cfg["processed_dir"], data_cfg["domains"], "train", "asc")
    if args.limit:
        ate = ate[: args.limit]
        kept = {ex["id"] for ex in ate}
        asc = [ex for ex in asc if sentence_id(ex) in kept]
    ate_train, ate_val, asc_train, asc_val = split_train_val(ate, asc, data_cfg["val_fraction"], seed)
    print(f"Training sentences: {len(ate_train)} | validation sentences: {len(ate_val)}")

    started = time.time()

    # --- Stage 1: the highlighter
    print("Training the aspect extractor (highlighter)...")
    extractor = AspectExtractor(cfg["model"]["encoder"], dropout=cfg["model"]["dropout"])

    def extractor_val_score(model):
        predicted = predict_tags(model, ate_val, tokenizer, device, max_length)
        return extraction_f1([ex["tags"] for ex in ate_val], predicted)["f1"]

    extractor, extractor_history = train_model(
        extractor, ExtractionDataset(ate_train, tokenizer, max_length),
        extractor_val_score, cfg, device, tokenizer.pad_token_id,
    )

    # --- Stage 2: the judge
    print("Training the sentiment classifier (judge)...")
    classifier = AspectSentimentClassifier(cfg["model"]["encoder"], dropout=cfg["model"]["dropout"])

    def classifier_val_score(model):
        predicted = predict_polarities(model, asc_val, tokenizer, device, max_length)
        return sentiment_scores([ex["label"] for ex in asc_val], predicted)["macro_f1"]

    classifier, classifier_history = train_model(
        classifier, SentimentDataset(asc_train, tokenizer, max_length),
        classifier_val_score, cfg, device, tokenizer.pad_token_id,
    )
    train_minutes = (time.time() - started) / 60

    # --- Test on each domain separately (laptops and restaurants)
    test_results = {}
    for domain in ["laptops", "restaurants"]:
        ate_test = load_domains(data_cfg["processed_dir"], [domain], "test", "ate")
        asc_test = load_domains(data_cfg["processed_dir"], [domain], "test", "asc")
        results, rows = evaluate_pipeline(extractor, classifier, ate_test, asc_test, tokenizer, device, max_length)
        test_results[domain] = results
        with open(run_dir / f"predictions_{domain}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"Test {domain}: extraction F1 {results['extraction']['f1']:.4f} | "
            f"sentiment acc {results['sentiment']['accuracy']:.4f} | "
            f"end-to-end F1 {results['end_to_end']['f1']:.4f}"
        )

    metrics = {
        "run_name": cfg["run_name"],
        "seed": seed,
        "config": cfg,
        "train_minutes": round(train_minutes, 2),
        "parameters": {"extractor": count_parameters(extractor), "classifier": count_parameters(classifier)},
        "history": {"extractor": extractor_history, "classifier": classifier_history},
        "test": test_results,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if args.save_model:
        torch.save(extractor.state_dict(), run_dir / "extractor.pt")
        torch.save(classifier.state_dict(), run_dir / "classifier.pt")
        tokenizer.save_pretrained(run_dir / "tokenizer")
        print(f"Model saved in {run_dir}")

    return metrics


if __name__ == "__main__":
    main()
