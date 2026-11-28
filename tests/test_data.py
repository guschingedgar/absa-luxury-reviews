"""Tests for src/data.py: the word -> piece label alignment."""

import pytest

pytest.importorskip("transformers")

from src.data import (
    IGNORE,
    ExtractionDataset,
    JointDataset,
    SentimentDataset,
    align_labels,
    pad_batch,
    pad_joint_batch,
    to_joint_examples,
)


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


def test_joint_dataset_maps_aspects_to_pieces(tiny_tokenizer):
    ate = [{"id": "s1", "text": "The monogram canvas is gorgeous",
            "tokens": ["The", "monogram", "canvas", "is", "gorgeous"],
            "tags": ["O", "B-ASP", "I-ASP", "O", "O"]}]
    asc = [{"id": "s1_0", "text": "The monogram canvas is gorgeous",
            "aspect": "monogram canvas", "start": 4, "end": 19, "label": "positive"}]
    examples = to_joint_examples(ate, asc)
    assert examples[0]["aspects"] == [(1, 3, "positive")]
    item = JointDataset(examples, tiny_tokenizer)[0]
    # pieces: [CLS] the mono ##gram canvas is gorgeous [SEP] -> aspect = pieces 2..4
    assert item["spans"] == [(2, 5)]
    assert item["span_labels"] == [0]


def test_pad_joint_batch_collects_spans_with_sentence_index():
    batch = [
        {"input_ids": [2, 5, 6, 3], "attention_mask": [1, 1, 1, 1], "labels": [IGNORE, 1, 0, IGNORE],
         "spans": [(1, 2)], "span_labels": [1]},
        {"input_ids": [2, 3], "attention_mask": [1, 1], "labels": [IGNORE, IGNORE],
         "spans": [], "span_labels": []},
    ]
    out = pad_joint_batch(batch)
    assert out["spans"].tolist() == [[0, 1, 2]]
    assert out["span_labels"].tolist() == [1]
