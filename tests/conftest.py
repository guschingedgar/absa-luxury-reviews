"""Shared test fixtures: a tiny tokenizer and a tiny BERT config, built offline."""

import pytest

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
         "the", "mono", "##gram", "canvas", "is", "gorgeous", "leather", "stitching", "."]


@pytest.fixture
def tiny_tokenizer(tmp_path):
    """A WordPiece tokenizer with a 14-word vocabulary (no download)."""
    from transformers import BertTokenizerFast

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(VOCAB), encoding="utf-8")
    try:  # transformers >= 5 takes `vocab`
        tokenizer = BertTokenizerFast(vocab=str(vocab_file), do_lower_case=True)
    except TypeError:  # transformers 4.x takes `vocab_file`
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    if tokenizer.tokenize("the") != ["the"]:  # 4.x silently ignores an unknown kwarg
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    return tokenizer


@pytest.fixture
def tiny_config():
    """A 2-layer, 32-dimension BERT config: random weights, runs in milliseconds."""
    from transformers import BertConfig

    return BertConfig(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=2, intermediate_size=64)
