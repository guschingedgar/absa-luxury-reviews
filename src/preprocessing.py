"""Load SemEval-2014 Task 4 XML files and turn them into model-ready examples.

Two views of the same data are produced:

* **Aspect term extraction (ATE)** - one example per sentence: word tokens plus
  BIO tags (``B-ASP`` = first word of an aspect, ``I-ASP`` = inside, ``O`` = outside).
* **Aspect sentiment classification (ASC)** - one example per (sentence, aspect)
  pair, labelled positive / negative / neutral.

Run as a script to write JSONL files to ``data/processed/``:
    python -m src.preprocessing
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

POLARITIES = ("positive", "negative", "neutral")
BIO_LABELS = ("O", "B-ASP", "I-ASP")

# A token is either a run of letters/digits, or one single punctuation mark.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Aspect:
    """One annotated aspect term, with character offsets in the sentence."""

    term: str
    polarity: str
    start: int  # inclusive character offset
    end: int  # exclusive character offset


@dataclass
class Sentence:
    """One review sentence and its aspect annotations."""

    id: str
    text: str
    aspects: list[Aspect] = field(default_factory=list)


def parse_semeval_xml(path: str | Path, drop_conflict: bool = True) -> list[Sentence]:
    """Parse a SemEval-2014 Task 4 XML file.

    Args:
        path: Path to the XML file.
        drop_conflict: Remove aspects labelled ``conflict`` (both positive and
            negative). This is the standard choice in the ABSA literature.

    Returns:
        A list of sentences, including those without any aspect.
    """
    sentences: list[Sentence] = []
    for node in ET.parse(path).getroot().iter("sentence"):
        text = node.findtext("text", default="")
        aspects = [
            Aspect(
                term=a.get("term", ""),
                polarity=a.get("polarity", ""),
                start=int(a.get("from", 0)),
                end=int(a.get("to", 0)),
            )
            for a in node.iter("aspectTerm")
        ]
        if drop_conflict:
            aspects = [a for a in aspects if a.polarity != "conflict"]
        sentences.append(Sentence(id=node.get("id", ""), text=text, aspects=aspects))
    return sentences


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text into word tokens and keep each token's character span.

    >>> tokenize_with_offsets("Great screen!")
    [('Great', 0, 5), ('screen', 6, 12), ('!', 12, 13)]
    """
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def bio_tags(text: str, aspects: list[Aspect]) -> tuple[list[str], list[str]]:
    """Return word tokens and their BIO tags for one sentence.

    A token belongs to an aspect if its character span overlaps the aspect's
    span. The first such token gets ``B-ASP``, the following ones ``I-ASP``.
    """
    tokens = tokenize_with_offsets(text)
    tags = ["O"] * len(tokens)
    for aspect in aspects:
        inside = [
            i for i, (_, s, e) in enumerate(tokens) if s < aspect.end and e > aspect.start
        ]
        for rank, i in enumerate(inside):
            tags[i] = "B-ASP" if rank == 0 else "I-ASP"
    return [t for t, _, _ in tokens], tags


def to_ate_examples(sentences: list[Sentence]) -> list[dict]:
    """Build aspect-term-extraction examples (one per sentence)."""
    examples = []
    for s in sentences:
        tokens, tags = bio_tags(s.text, s.aspects)
        examples.append({"id": s.id, "text": s.text, "tokens": tokens, "tags": tags})
    return examples


def to_asc_examples(sentences: list[Sentence]) -> list[dict]:
    """Build aspect-sentiment examples (one per sentence-aspect pair)."""
    return [
        {
            "id": f"{s.id}_{i}",
            "text": s.text,
            "aspect": a.term,
            "start": a.start,
            "end": a.end,
            "label": a.polarity,
        }
        for s in sentences
        for i, a in enumerate(s.aspects)
    ]


def dataset_stats(sentences: list[Sentence]) -> dict:
    """Return simple statistics for the README / report."""
    polarities = Counter(a.polarity for s in sentences for a in s.aspects)
    n_aspects = sum(polarities.values())
    return {
        "sentences": len(sentences),
        "sentences_with_aspects": sum(1 for s in sentences if s.aspects),
        "sentences_multi_aspect": sum(1 for s in sentences if len(s.aspects) > 1),
        "aspects": n_aspects,
        **{p: polarities.get(p, 0) for p in POLARITIES},
    }


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Process every raw XML file into ATE and ASC JSONL files."""
    files = sorted(RAW_DIR.glob("*.xml"))
    if not files:
        raise SystemExit("No raw data. Run: python data/scripts/download_semeval14.py")
    for xml_path in files:
        sentences = parse_semeval_xml(xml_path)
        name = xml_path.stem  # e.g. laptops_train
        _write_jsonl(to_ate_examples(sentences), PROCESSED_DIR / f"{name}_ate.jsonl")
        _write_jsonl(to_asc_examples(sentences), PROCESSED_DIR / f"{name}_asc.jsonl")
        print(name, dataset_stats(sentences))


if __name__ == "__main__":
    main()
