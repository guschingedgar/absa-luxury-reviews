"""Turn processed examples into the numbers a BERT model reads.

The key problem solved here: BERT cuts words into smaller pieces
("monogram" -> "mono", "##gram") and adds special tokens ([CLS], [SEP]).
Our labels are per WORD, so they must be stretched to match the PIECES.

Rule used (the standard one):
* the first piece of each word gets the word's label,
* every other piece, the special tokens and the padding get IGNORE (-100),
  which PyTorch's cross-entropy loss skips.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.preprocessing import BIO_LABELS, POLARITIES, tokenize_with_offsets

IGNORE = -100  # positions with this label are not graded by the loss

BIO2ID = {label: i for i, label in enumerate(BIO_LABELS)}  # O=0, B-ASP=1, I-ASP=2
POL2ID = {label: i for i, label in enumerate(POLARITIES)}  # positive=0, negative=1, neutral=2


def tokenizer_for(encoder_name: str):
    """Load the tokenizer that matches an encoder.

    RoBERTa-style tokenizers need `add_prefix_space=True` when they are given
    text already split into words (which is what we do for tagging).
    """
    from transformers import AutoTokenizer

    if "roberta" in encoder_name.lower():
        return AutoTokenizer.from_pretrained(encoder_name, add_prefix_space=True)
    return AutoTokenizer.from_pretrained(encoder_name)


def load_jsonl(path: str | Path) -> list[dict]:
    """Read one JSON object per line."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def align_labels(word_ids: list[int | None], word_labels: list[int]) -> list[int]:
    """Stretch per-word labels to per-piece labels.

    Args:
        word_ids: For each piece, the index of the word it came from, or None
            for special tokens / padding (this is what ``tokenizer.word_ids()`` gives).
        word_labels: One label id per word.

    Returns:
        One label per piece: the word's label on its first piece, IGNORE elsewhere.

    >>> # [CLS] the mono ##gram canvas [SEP]
    >>> align_labels([None, 0, 1, 1, 2, None], [0, 1, 2])
    [-100, 0, 1, -100, 2, -100]
    """
    aligned: list[int] = []
    previous: int | None = None
    for word_id in word_ids:
        if word_id is None or word_id == previous:
            aligned.append(IGNORE)
        else:
            aligned.append(word_labels[word_id])
        previous = word_id
    return aligned


def first_piece_positions(word_ids: list[int | None]) -> list[int]:
    """Index of the first piece of every word (used to read predictions back per word).

    >>> first_piece_positions([None, 0, 1, 1, 2, None])
    [1, 2, 4]
    """
    positions, previous = [], None
    for i, word_id in enumerate(word_ids):
        if word_id is not None and word_id != previous:
            positions.append(i)
        previous = word_id
    return positions


class ExtractionDataset(Dataset):
    """Aspect-term-extraction examples, tokenized with aligned BIO labels."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128) -> None:
        self.examples = examples
        self.encodings = tokenizer(
            [ex["tokens"] for ex in examples],
            is_split_into_words=True,  # we give words, the tokenizer cuts them into pieces
            truncation=True,
            max_length=max_length,
        )
        self.labels = [
            align_labels(self.encodings.word_ids(i), [BIO2ID[t] for t in ex["tags"]])
            for i, ex in enumerate(examples)
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.labels[i],
        }


class SentimentDataset(Dataset):
    """Aspect-sentiment examples encoded as the pair  [CLS] sentence [SEP] aspect [SEP]."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128) -> None:
        self.examples = examples
        self.encodings = tokenizer(
            [ex["text"] for ex in examples],
            [ex["aspect"] for ex in examples],
            truncation="only_first",  # if too long, cut the sentence, never the aspect
            max_length=max_length,
        )
        # Examples without a label (new reviews at prediction time) get IGNORE
        self.labels = [POL2ID[ex["label"]] if "label" in ex else IGNORE for ex in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, list[int] | int]:
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.labels[i],
        }


def pad_batch(batch: list[dict], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """Collate function: pad every sequence in a batch to the same length.

    Padding pieces get attention 0 (the model ignores them) and, for
    per-piece labels, IGNORE (the loss ignores them).
    """
    longest = max(len(item["input_ids"]) for item in batch)

    def pad(seq: list[int], value: int) -> list[int]:
        """Add `value` at the end of `seq` until it is as long as the longest item."""
        return seq + [value] * (longest - len(seq))

    out = {
        "input_ids": torch.tensor([pad(b["input_ids"], pad_token_id) for b in batch]),
        "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
    }
    if isinstance(batch[0]["labels"], list):  # extraction: one label per piece
        out["labels"] = torch.tensor([pad(b["labels"], IGNORE) for b in batch])
    else:  # sentiment: one label per example
        out["labels"] = torch.tensor([b["labels"] for b in batch])
    return out


# ---------------------------------------------------------------- joint model


def char_to_word_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Convert a character span into a word span (first word, last word + 1).

    >>> char_to_word_span("The monogram canvas is fine.", 4, 19)
    (1, 3)
    """
    words = tokenize_with_offsets(text)
    inside = [i for i, (_, s, e) in enumerate(words) if s < end and e > start]
    return inside[0], inside[-1] + 1


def to_joint_examples(ate: list[dict], asc: list[dict]) -> list[dict]:
    """Merge the two views into one example per sentence for the joint model.

    Each example keeps the words and BIO tags, plus its aspects as
    (first word, last word + 1, polarity).
    """
    aspects_by_sentence: dict[str, list] = {ex["id"]: [] for ex in ate}
    for ex in asc:
        start, end = char_to_word_span(ex["text"], ex["start"], ex["end"])
        aspects_by_sentence[ex["id"].rsplit("_", 1)[0]].append((start, end, ex["label"]))
    return [{**ex, "aspects": aspects_by_sentence[ex["id"]]} for ex in ate]


def word_span_to_pieces(word_ids: list[int | None], start: int, end: int) -> tuple[int, int] | None:
    """Find the pieces that belong to words start..end-1 (None if cut off by truncation).

    >>> word_span_to_pieces([None, 0, 1, 1, 2, None], 1, 3)   # "mono ##gram canvas"
    (2, 5)
    """
    positions = [i for i, w in enumerate(word_ids) if w is not None and start <= w < end]
    if not positions:
        return None
    return positions[0], positions[-1] + 1


class JointDataset(Dataset):
    """Sentences with aligned BIO labels AND their aspect spans in piece positions."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128) -> None:
        self.examples = examples
        self.encodings = tokenizer(
            [ex["tokens"] for ex in examples],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )
        self.labels, self.spans, self.span_labels = [], [], []
        for i, ex in enumerate(examples):
            word_ids = self.encodings.word_ids(i)
            self.labels.append(align_labels(word_ids, [BIO2ID[t] for t in ex["tags"]]))
            spans, polarities = [], []
            for start, end, polarity in ex["aspects"]:
                pieces = word_span_to_pieces(word_ids, start, end)
                if pieces is not None:  # skip aspects lost to truncation
                    spans.append(pieces)
                    polarities.append(POL2ID[polarity])
            self.spans.append(spans)
            self.span_labels.append(polarities)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.labels[i],
            "spans": self.spans[i],
            "span_labels": self.span_labels[i],
        }


def pad_joint_batch(batch: list[dict], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """Collate function for the joint model.

    Pads like `pad_batch`, and gathers all aspect spans of the batch into one
    tensor of rows (sentence index in the batch, first piece, last piece + 1).
    """
    out = pad_batch(
        [{k: item[k] for k in ("input_ids", "attention_mask", "labels")} for item in batch],
        pad_token_id,
    )
    spans = [(b, start, end) for b, item in enumerate(batch) for start, end in item["spans"]]
    out["spans"] = torch.tensor(spans, dtype=torch.long).reshape(-1, 3)
    out["span_labels"] = torch.tensor(
        [label for item in batch for label in item["span_labels"]], dtype=torch.long
    )
    return out
