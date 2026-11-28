"""Evaluation metrics for the three ABSA levels required by the brief.

1. Aspect extraction F1   - did we find the right aspect spans?
2. Aspect sentiment       - accuracy and macro-F1, given the gold aspects.
3. End-to-end pair F1     - a prediction counts only if BOTH the span and the
                            sentiment are right (the strictest metric).

All extraction metrics use exact span matching, the standard in SemEval.
"""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score

Span = tuple[int, int]  # (start token index, end token index exclusive)


def bio_to_spans(tags: list[str]) -> list[Span]:
    """Convert a BIO tag sequence into aspect spans.

    An ``I-ASP`` that does not follow ``B-ASP``/``I-ASP`` starts a new span
    (lenient decoding, so a slightly wrong model output is still usable).

    >>> bio_to_spans(["O", "B-ASP", "I-ASP", "O", "B-ASP"])
    [(1, 3), (4, 5)]
    """
    spans: list[Span] = []
    start: int | None = None
    for i, tag in enumerate(tags):
        if tag == "B-ASP" or (tag == "I-ASP" and start is None):
            if start is not None:
                spans.append((start, i))
            start = i
        elif tag == "O" and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def _prf(n_correct: int, n_pred: int, n_gold: int) -> dict[str, float]:
    precision = n_correct / n_pred if n_pred else 0.0
    recall = n_correct / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def extraction_f1(gold_tags: list[list[str]], pred_tags: list[list[str]]) -> dict[str, float]:
    """Exact-match span precision / recall / F1 over a corpus of sentences."""
    n_correct = n_pred = n_gold = 0
    for gold, pred in zip(gold_tags, pred_tags, strict=True):
        g, p = set(bio_to_spans(gold)), set(bio_to_spans(pred))
        n_correct += len(g & p)
        n_pred += len(p)
        n_gold += len(g)
    return _prf(n_correct, n_pred, n_gold)


def sentiment_scores(gold: list[str], pred: list[str]) -> dict[str, float]:
    """Accuracy and macro-F1 for aspect sentiment classification."""
    if not gold:  # nothing to score (e.g. a tiny validation set with no aspects)
        return {"accuracy": 0.0, "macro_f1": 0.0}
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
    }


def pair_f1(
    gold_pairs: list[set[tuple[Span, str]]],
    pred_pairs: list[set[tuple[Span, str]]],
) -> dict[str, float]:
    """End-to-end F1: each item is a sentence's set of ((start, end), polarity)."""
    n_correct = n_pred = n_gold = 0
    for gold, pred in zip(gold_pairs, pred_pairs, strict=True):
        n_correct += len(gold & pred)
        n_pred += len(pred)
        n_gold += len(gold)
    return _prf(n_correct, n_pred, n_gold)
