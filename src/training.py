"""Train and evaluate one model: the pipeline or the joint model.

What one run does:
1. Load the training sentences and keep 10% aside as a validation set.
2. Train the model(s), keeping the best epoch on validation:
   - pipeline: first the highlighter (AspectExtractor), then the judge
     (AspectSentimentClassifier), each trained on its own;
   - joint: one model (JointABSA) trained on both jobs at once.
3. Test on the untouched test set of each domain, with the 3 metrics.
4. Save metrics.json (scores + training history) and predictions_<domain>.jsonl
   (every test sentence with gold and predicted aspects, for the error analysis).

Usage:
    python -m src.training --config configs/config.yaml
    python -m src.training --config configs/experiments/joint_bert_laptops.yaml --seed 13
    python -m src.training --config configs/config.yaml --limit 64 --epochs 1   # quick check
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

from collections.abc import Callable, Iterator

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from models.advanced import JointABSA
from models.baseline import AspectExtractor, AspectSentimentClassifier
from models.utils import count_parameters, get_device, set_seed
from src.data import (
    BIO2ID,
    IGNORE,
    POL2ID,
    ExtractionDataset,
    JointDataset,
    SentimentDataset,
    char_to_word_span,
    first_piece_positions,
    load_jsonl,
    pad_batch,
    pad_joint_batch,
    to_joint_examples,
    tokenizer_for,
    word_span_to_pieces,
)
from src.evaluation import bio_to_spans, extraction_f1, pair_f1, sentiment_scores
from src.preprocessing import tokenize_with_offsets

# Reverse dictionaries: label number -> label name
ID2BIO = {i: label for label, i in BIO2ID.items()}
ID2POL = {i: label for label, i in POL2ID.items()}

loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)  # positions marked -100 are not graded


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

    Returns:
        ate_train, ate_val, asc_train, asc_val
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


def train_model(
    model: nn.Module,
    dataset: Dataset,
    collate_fn: Callable[[list], dict],
    compute_loss: Callable[[nn.Module, dict], torch.Tensor],
    evaluate_fn: Callable[[nn.Module], float],
    cfg: dict,
    device: torch.device,
) -> tuple[nn.Module, list[dict]]:
    """Generic training loop, used for all three models.

    Args:
        compute_loss: function(model, batch) -> loss for one batch.
        evaluate_fn: function(model) -> validation score (higher is better).

    After each epoch we compute the validation score and keep a copy of the
    weights from the best epoch, which are reloaded at the end. So a model that
    got worse in its last epochs (overfitting) is not kept.

    Returns:
        The model with its best weights, and the per-epoch history.
    """
    settings = cfg["training"]
    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True, collate_fn=collate_fn)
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

    model.to(device)
    best_score, best_weights, history = -1.0, None, []

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = compute_loss(model, batch)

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


def classification_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    """Loss for the pipeline models.

    Flattening makes the same line work for both: the highlighter's
    (batch, pieces, 3) becomes (batch*pieces, 3); the judge's (batch, 3) stays as is.
    """
    logits = model(batch["input_ids"], batch["attention_mask"])
    return loss_fn(logits.reshape(-1, logits.size(-1)), batch["labels"].reshape(-1))


def make_joint_loss(sentiment_weight: float) -> Callable[[nn.Module, dict], torch.Tensor]:
    """Loss for the joint model: tagging loss + weight * sentiment loss."""

    def joint_loss(model: nn.Module, batch: dict) -> torch.Tensor:
        """Loss of one batch for the joint model."""
        out = model(batch["input_ids"], batch["attention_mask"], batch["spans"])
        tagging = loss_fn(out["bio_logits"].reshape(-1, 3), batch["labels"].reshape(-1))
        if len(batch["span_labels"]) == 0:  # no aspect in this batch
            return tagging
        sentiment = loss_fn(out["sentiment_logits"], batch["span_labels"])
        return tagging + sentiment_weight * sentiment

    return joint_loss


# ---------------------------------------------------------------- prediction


def batches(
    dataset: Dataset, collate_fn: Callable[[list], dict], batch_size: int = 32
) -> Iterator[tuple[list[int], dict]]:
    """Yield (indices, padded batch) over a dataset, in order."""
    for start in range(0, len(dataset), batch_size):
        indices = list(range(start, min(start + batch_size, len(dataset))))
        yield indices, collate_fn([dataset[i] for i in indices])


def tags_from_pieces(best_labels: torch.Tensor, word_ids: list, n_words: int) -> list[str]:
    """Read one BIO tag per word, from the first piece of each word.

    Words cut off because the sentence was too long get "O".
    """
    tags = [ID2BIO[best_labels[p].item()] for p in first_piece_positions(word_ids)]
    return tags + ["O"] * (n_words - len(tags))


@torch.no_grad()
def predict_tags(
    model: nn.Module, examples: list[dict], tokenizer: PreTrainedTokenizerBase, device: torch.device, max_length: int
) -> list[list[str]]:
    """Pipeline highlighter: one BIO tag per word for each sentence."""
    dataset = ExtractionDataset(examples, tokenizer, max_length)
    model.eval()
    predictions = []
    for indices, batch in batches(dataset, lambda b: pad_batch(b, tokenizer.pad_token_id)):
        best = model(batch["input_ids"].to(device), batch["attention_mask"].to(device)).argmax(-1).cpu()
        for row, i in enumerate(indices):
            predictions.append(tags_from_pieces(best[row], dataset.encodings.word_ids(i), len(examples[i]["tokens"])))
    return predictions


@torch.no_grad()
def predict_polarities(
    model: nn.Module, examples: list[dict], tokenizer: PreTrainedTokenizerBase, device: torch.device, max_length: int
) -> list[str]:
    """Pipeline judge: positive / negative / neutral for each (sentence, aspect) example."""
    if not examples:
        return []
    dataset = SentimentDataset(examples, tokenizer, max_length)
    model.eval()
    predictions = []
    for _, batch in batches(dataset, lambda b: pad_batch(b, tokenizer.pad_token_id)):
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        predictions += [ID2POL[label] for label in logits.argmax(-1).tolist()]
    return predictions


@torch.no_grad()
def predict_joint(
    model: nn.Module, examples: list[dict], tokenizer: PreTrainedTokenizerBase, device: torch.device, max_length: int
) -> tuple[list[list[str]], list[str], list[str], dict[str, set]]:
    """Joint model: tags, polarities of the correct aspects, and predicted pairs.

    The encoder runs once per batch; both heads read the same vectors.

    Returns:
        pred_tags: one BIO tag list per sentence.
        gold_polarities, pred_polarities: for the correct aspects (sentiment metric).
        pred_pairs: {sentence id: {((first word, last word + 1), polarity), ...}}.
    """
    dataset = JointDataset(examples, tokenizer, max_length)
    model.eval()
    pred_tags, gold_polarities, pred_polarities = [], [], []
    pred_pairs = {ex["id"]: set() for ex in examples}

    for indices, batch in batches(dataset, lambda b: pad_joint_batch(b, tokenizer.pad_token_id)):
        hidden = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        best = model.tag(hidden).argmax(-1).cpu()

        # Sentiment of the CORRECT aspects (same metric as the pipeline judge)
        gold_scores = model.classify_spans(hidden, batch["spans"])
        gold_polarities += [ID2POL[label] for label in batch["span_labels"].tolist()]
        pred_polarities += [ID2POL[label] for label in gold_scores.argmax(-1).tolist()]

        # Sentiment of the aspects the tagging head FOUND (end-to-end)
        found_spans, found_owners = [], []
        for row, i in enumerate(indices):
            word_ids = dataset.encodings.word_ids(i)
            tags = tags_from_pieces(best[row], word_ids, len(examples[i]["tokens"]))
            pred_tags.append(tags)
            for start, end in bio_to_spans(tags):
                pieces = word_span_to_pieces(word_ids, start, end)
                if pieces is not None:
                    found_spans.append((row, *pieces))
                    found_owners.append((examples[i]["id"], (start, end)))
        if found_spans:
            scores = model.classify_spans(hidden, torch.tensor(found_spans))
            for (sid, span), label in zip(found_owners, scores.argmax(-1).tolist()):
                pred_pairs[sid].add((span, ID2POL[label]))

    return pred_tags, gold_polarities, pred_polarities, pred_pairs


# ---------------------------------------------------------------- evaluation


def score_predictions(
    ate: list[dict],
    asc: list[dict],
    pred_tags: list[list[str]],
    gold_polarities: list[str],
    pred_polarities: list[str],
    pred_pairs: dict[str, set],
) -> tuple[dict, list[dict]]:
    """Compute the 3 metrics and the per-sentence rows, the same way for both models."""
    results = {
        "extraction": extraction_f1([ex["tags"] for ex in ate], pred_tags),
        "sentiment": sentiment_scores(gold_polarities, pred_polarities),
    }

    gold_pairs = {ex["id"]: set() for ex in ate}
    for ex in asc:
        gold_pairs[sentence_id(ex)].add((char_to_word_span(ex["text"], ex["start"], ex["end"]), ex["label"]))
    ids = [ex["id"] for ex in ate]
    results["end_to_end"] = pair_f1([gold_pairs[i] for i in ids], [pred_pairs[i] for i in ids])

    # Rows for the error analysis: readable aspect words instead of word numbers
    rows = []
    for ex in ate:
        def readable(pairs: set) -> list[tuple[str, str]]:
            """Aspect words and polarity, sorted, instead of word positions."""
            return sorted((" ".join(ex["tokens"][s:e]), polarity) for (s, e), polarity in pairs)

        rows.append({
            "id": ex["id"],
            "text": ex["text"],
            "gold": readable(gold_pairs[ex["id"]]),
            "predicted": readable(pred_pairs[ex["id"]]),
            "correct": gold_pairs[ex["id"]] == pred_pairs[ex["id"]],
        })
    return results, rows


def evaluate_pipeline(
    models: tuple[nn.Module, nn.Module],
    ate: list[dict],
    asc: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int,
) -> tuple[dict, list[dict]]:
    """Run the highlighter, then the judge on what it found, and score everything."""
    extractor, classifier = models
    pred_tags = predict_tags(extractor, ate, tokenizer, device, max_length)
    pred_polarities = predict_polarities(classifier, asc, tokenizer, device, max_length)

    # The judge rates every aspect the highlighter found
    found = []
    for ex, tags in zip(ate, pred_tags):
        words = tokenize_with_offsets(ex["text"])
        for start, end in bio_to_spans(tags):
            aspect_text = ex["text"][words[start][1] : words[end - 1][2]]
            found.append({"sentence": ex["id"], "span": (start, end), "text": ex["text"], "aspect": aspect_text})
    pred_pairs = {ex["id"]: set() for ex in ate}
    for item, polarity in zip(found, predict_polarities(classifier, found, tokenizer, device, max_length)):
        pred_pairs[item["sentence"]].add((item["span"], polarity))

    gold_polarities = [ex["label"] for ex in asc]
    return score_predictions(ate, asc, pred_tags, gold_polarities, pred_polarities, pred_pairs)


def evaluate_joint(
    model: nn.Module,
    ate: list[dict],
    asc: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int,
) -> tuple[dict, list[dict]]:
    """Run the joint model and score everything."""
    pred_tags, gold_polarities, pred_polarities, pred_pairs = predict_joint(
        model, to_joint_examples(ate, asc), tokenizer, device, max_length
    )
    return score_predictions(ate, asc, pred_tags, gold_polarities, pred_polarities, pred_pairs)


# ---------------------------------------------------------------- the two experiments


def train_pipeline(
    cfg: dict, data: tuple[list[dict], ...], tokenizer: PreTrainedTokenizerBase, device: torch.device
) -> tuple[tuple[nn.Module, nn.Module], dict]:
    """Train the highlighter, then the judge. Returns ((extractor, classifier), history)."""
    ate_train, ate_val, asc_train, asc_val = data
    encoder, dropout, max_length = cfg["model"]["encoder"], cfg["model"]["dropout"], cfg["data"]["max_length"]
    collate = lambda batch: pad_batch(batch, tokenizer.pad_token_id)  # noqa: E731

    print("Training the aspect extractor (highlighter)...")

    def extractor_score(model: nn.Module) -> float:
        """Validation extraction F1, used to pick the best epoch."""
        predicted = predict_tags(model, ate_val, tokenizer, device, max_length)
        return extraction_f1([ex["tags"] for ex in ate_val], predicted)["f1"]

    extractor, extractor_history = train_model(
        AspectExtractor(encoder, dropout=dropout), ExtractionDataset(ate_train, tokenizer, max_length),
        collate, classification_loss, extractor_score, cfg, device,
    )

    print("Training the sentiment classifier (judge)...")

    def classifier_score(model: nn.Module) -> float:
        """Validation sentiment macro-F1, used to pick the best epoch."""
        predicted = predict_polarities(model, asc_val, tokenizer, device, max_length)
        return sentiment_scores([ex["label"] for ex in asc_val], predicted)["macro_f1"]

    classifier, classifier_history = train_model(
        AspectSentimentClassifier(encoder, dropout=dropout), SentimentDataset(asc_train, tokenizer, max_length),
        collate, classification_loss, classifier_score, cfg, device,
    )
    return (extractor, classifier), {"extractor": extractor_history, "classifier": classifier_history}


def train_joint(
    cfg: dict, data: tuple[list[dict], ...], tokenizer: PreTrainedTokenizerBase, device: torch.device
) -> tuple[nn.Module, dict]:
    """Train the joint model on both jobs at once. Returns (model, history)."""
    ate_train, ate_val, asc_train, asc_val = data
    max_length = cfg["data"]["max_length"]

    print("Training the joint model (tagging + sentiment)...")

    def joint_score(model: nn.Module) -> float:
        """Validation end-to-end F1, used to pick the best epoch."""
        # Best epoch = best end-to-end F1 on validation (both jobs right)
        results, _ = evaluate_joint(model, ate_val, asc_val, tokenizer, device, max_length)
        return results["end_to_end"]["f1"]

    model, history = train_model(
        JointABSA(cfg["model"]["encoder"], dropout=cfg["model"]["dropout"]),
        JointDataset(to_joint_examples(ate_train, asc_train), tokenizer, max_length),
        lambda batch: pad_joint_batch(batch, tokenizer.pad_token_id),
        make_joint_loss(float(cfg["model"].get("joint_sentiment_weight", 1.0))),
        joint_score, cfg, device,
    )
    return model, {"joint": history}


# ---------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. Anything not given here comes from the config file."""
    parser = argparse.ArgumentParser(description="Train and evaluate an ABSA model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--seed", type=int, help="overrides the seed in the config")
    parser.add_argument("--epochs", type=int, help="overrides the number of epochs")
    parser.add_argument("--output-dir", help="overrides the output folder (e.g. on Google Drive)")
    parser.add_argument("--limit", type=int, help="use only N training sentences (quick check)")
    parser.add_argument("--save-model", action="store_true", help="save the trained weights")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Run one full experiment and return its metrics."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir

    seed, data_cfg, max_length = cfg["seed"], cfg["data"], cfg["data"]["max_length"]
    model_type = cfg["model"]["type"]
    set_seed(seed)
    device = get_device()
    run_dir = Path(cfg["training"]["output_dir"]) / cfg["run_name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {run_dir} | model: {model_type} | device: {device}")

    # --- Data
    tokenizer = tokenizer_for(cfg["model"]["encoder"])
    ate = load_domains(data_cfg["processed_dir"], data_cfg["domains"], "train", "ate")
    asc = load_domains(data_cfg["processed_dir"], data_cfg["domains"], "train", "asc")
    if args.limit:
        ate = ate[: args.limit]
        kept = {ex["id"] for ex in ate}
        asc = [ex for ex in asc if sentence_id(ex) in kept]
    data = split_train_val(ate, asc, data_cfg["val_fraction"], seed)
    print(f"Training sentences: {len(data[0])} | validation sentences: {len(data[1])}")

    # --- Training
    started = time.time()
    if model_type == "pipeline":
        trained, history = train_pipeline(cfg, data, tokenizer, device)
        evaluate = evaluate_pipeline
        parameters = {"extractor": count_parameters(trained[0]), "classifier": count_parameters(trained[1])}
    elif model_type == "joint":
        trained, history = train_joint(cfg, data, tokenizer, device)
        evaluate = evaluate_joint
        parameters = {"joint": count_parameters(trained)}
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    train_minutes = (time.time() - started) / 60

    # --- Test on each domain separately (laptops and restaurants)
    test_results = {}
    for domain in ["laptops", "restaurants"]:
        ate_test = load_domains(data_cfg["processed_dir"], [domain], "test", "ate")
        asc_test = load_domains(data_cfg["processed_dir"], [domain], "test", "asc")
        results, rows = evaluate(trained, ate_test, asc_test, tokenizer, device, max_length)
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
        "parameters": parameters,
        "history": history,
        "test": test_results,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if args.save_model:
        if model_type == "pipeline":
            torch.save(trained[0].state_dict(), run_dir / "extractor.pt")
            torch.save(trained[1].state_dict(), run_dir / "classifier.pt")
        else:
            torch.save(trained.state_dict(), run_dir / "joint.pt")
        tokenizer.save_pretrained(run_dir / "tokenizer")
        print(f"Model saved in {run_dir}")

    return metrics


if __name__ == "__main__":
    main()
