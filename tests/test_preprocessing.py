"""Unit tests for src/preprocessing.py (required by the brief)."""

from pathlib import Path

from src.preprocessing import (
    Aspect,
    bio_tags,
    dataset_stats,
    parse_semeval_xml,
    to_asc_examples,
    tokenize_with_offsets,
)

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sentences>
  <sentence id="1">
    <text>The battery life is great but the screen is dim.</text>
    <aspectTerms>
      <aspectTerm term="battery life" polarity="positive" from="4" to="16"/>
      <aspectTerm term="screen" polarity="negative" from="34" to="40"/>
    </aspectTerms>
  </sentence>
  <sentence id="2">
    <text>I bought it last week.</text>
  </sentence>
  <sentence id="3">
    <text>The keyboard is good and bad.</text>
    <aspectTerms>
      <aspectTerm term="keyboard" polarity="conflict" from="4" to="12"/>
    </aspectTerms>
  </sentence>
</sentences>
"""


def _write_sample(tmp_path: Path) -> Path:
    path = tmp_path / "sample.xml"
    path.write_text(SAMPLE_XML, encoding="utf-8")
    return path


def test_parse_keeps_all_sentences_and_drops_conflict(tmp_path):
    sentences = parse_semeval_xml(_write_sample(tmp_path))
    assert [s.id for s in sentences] == ["1", "2", "3"]
    assert len(sentences[0].aspects) == 2
    assert sentences[1].aspects == []
    assert sentences[2].aspects == []  # conflict removed


def test_parse_can_keep_conflict(tmp_path):
    sentences = parse_semeval_xml(_write_sample(tmp_path), drop_conflict=False)
    assert sentences[2].aspects[0].polarity == "conflict"


def test_tokenizer_offsets_match_text():
    text = "Windows 7, honestly... fine!"
    for token, start, end in tokenize_with_offsets(text):
        assert text[start:end] == token


def test_bio_tags_multi_word_and_multi_aspect():
    text = "The battery life is great but the screen is dim."
    aspects = [Aspect("battery life", "positive", 4, 16), Aspect("screen", "negative", 34, 40)]
    tokens, tags = bio_tags(text, aspects)
    assert len(tokens) == len(tags)
    assert tags[tokens.index("battery")] == "B-ASP"
    assert tags[tokens.index("life")] == "I-ASP"
    assert tags[tokens.index("screen")] == "B-ASP"
    assert tags.count("O") == len(tags) - 3


def test_asc_examples_one_per_aspect(tmp_path):
    examples = to_asc_examples(parse_semeval_xml(_write_sample(tmp_path)))
    assert [(e["aspect"], e["label"]) for e in examples] == [
        ("battery life", "positive"),
        ("screen", "negative"),
    ]


def test_stats(tmp_path):
    stats = dataset_stats(parse_semeval_xml(_write_sample(tmp_path)))
    assert stats["sentences"] == 3
    assert stats["aspects"] == 2
    assert stats["sentences_multi_aspect"] == 1
