"""Tests for src/data.py: the word -> piece label alignment."""

import pytest

pytest.importorskip("transformers")

from src.data import IGNORE, ExtractionDataset, SentimentDataset, align_labels, pad_batch


def test_align_labels_first_piece_only():
    # [CLS] the mono ##gram canvas [SEP]  with labels O, B-ASP, I-ASP
    assert align_labels([None, 0, 1, 1, 2, None], [0, 1, 2]) == [IGNORE, 0, 1, IGNORE, 2, IGNORE]


def test_monogram_is_split_and_labels_line_up(tiny_tokenizer):
    example = {"tokens": ["The", "monogram", "canvas", "is", "gorgeous"],
               "tags": ["O", "B-ASP", "I-ASP", "O", "O"]}
    item = ExtractionDataset([example], tiny_tokenizer)[0]
    pieces = tiny_tokenizer.convert_ids_to_tokens(item["input_ids"])
    assert pieces == ["[CLS]", "the", "mono", "##gram", "canvas", "is", "gorgeous", "[SEP]"]
    assert item["labels"] == [IGNORE, 0, 1, IGNORE, 2, 0, 0, IGNORE]
    # exactly one graded label per word
    assert sum(label != IGNORE for label in item["labels"]) == len(example["tokens"])


def test_sentiment_pair_encoding(tiny_tokenizer):
    example = {"text": "The leather is gorgeous.", "aspect": "leather", "label": "positive"}
    item = SentimentDataset([example], tiny_tokenizer)[0]
    pieces = tiny_tokenizer.convert_ids_to_tokens(item["input_ids"])
    assert pieces == ["[CLS]", "the", "leather", "is", "gorgeous", ".", "[SEP]", "leather", "[SEP]"]
    assert item["labels"] == 0  # positive


def test_pad_batch_pads_with_ignore():
    batch = [{"input_ids": [2, 5, 3], "attention_mask": [1, 1, 1], "labels": [IGNORE, 0, IGNORE]},
             {"input_ids": [2, 3], "attention_mask": [1, 1], "labels": [IGNORE, IGNORE]}]
    out = pad_batch(batch)
    assert out["input_ids"].shape == (2, 3)
    assert out["attention_mask"][1].tolist() == [1, 1, 0]
    assert out["labels"][1].tolist() == [IGNORE, IGNORE, IGNORE]
