"""Run a trained pipeline model on new text.

Used by the demo (app.py) and by the luxury-review analysis (src/luxury.py).

    predictor = ABSAPredictor.from_checkpoint("outputs/final_pipeline_roberta_both/seed_42")
    predictor.predict("The leather is gorgeous but the stitching came apart.")
    -> [{"aspect": "leather", "start": 4, "end": 11, "sentiment": "positive", "confidence": 0.98},
        {"aspect": "stitching", "start": 32, "end": 41, "sentiment": "negative", "confidence": 0.95}]
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from models.baseline import AspectExtractor, AspectSentimentClassifier
from models.utils import count_parameters, get_device
from src.data import SentimentDataset, pad_batch
from src.evaluation import bio_to_spans
from src.preprocessing import tokenize_with_offsets
from src.training import ID2POL, batches, predict_tags


class ABSAPredictor:
    """A trained highlighter + judge behind a simple predict() call."""

    def __init__(self, extractor, classifier, tokenizer, max_length: int = 128, device=None) -> None:
        self.device = device or get_device()
        self.extractor = extractor.to(self.device).eval()
        self.classifier = classifier.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length

    @classmethod
    def from_checkpoint(cls, run_dir: str | Path, device=None) -> "ABSAPredictor":
        """Load a run folder written by `src.training --save-model`."""
        run_dir = Path(run_dir)
        config = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["config"]
        encoder = config["model"]["encoder"]

        extractor = AspectExtractor(encoder)
        classifier = AspectSentimentClassifier(encoder)
        extractor.load_state_dict(torch.load(run_dir / "extractor.pt", map_location="cpu"))
        classifier.load_state_dict(torch.load(run_dir / "classifier.pt", map_location="cpu"))
        tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
        return cls(extractor, classifier, tokenizer, config["data"]["max_length"], device)

    def model_size(self) -> dict:
        """Number of parameters of each model (shown in the demo)."""
        return {"extractor": count_parameters(self.extractor), "classifier": count_parameters(self.classifier)}

    def predict(self, text: str) -> list[dict]:
        """Aspects found in one text, each with a sentiment and a confidence."""
        return self.predict_many([text])[0]

    def explain(self, text: str) -> dict:
        """Show both stages for one sentence: the words with their B/I/O tags, then the aspects."""
        aspects, tags = self._run([text])
        words = [word for word, _, _ in tokenize_with_offsets(text)]
        return {"words": words, "tags": tags[0], "aspects": aspects[0]}

    def predict_many(self, texts: list[str]) -> list[list[dict]]:
        """Same as predict(), for many texts at once (much faster on a GPU)."""
        return self._run(texts)[0]

    @torch.no_grad()
    def _run(self, texts: list[str]) -> tuple[list[list[dict]], list[list[str]]]:
        """Both stages for many texts. Returns (aspects per text, BIO tags per text)."""
        # 1) The highlighter finds the aspects, word by word
        words = [tokenize_with_offsets(text) for text in texts]
        examples = [{"tokens": [w for w, _, _ in ws], "tags": ["O"] * len(ws)} for ws in words]
        tags = predict_tags(self.extractor, examples, self.tokenizer, self.device, self.max_length)

        # 2) Turn word spans into character spans, to show them in the original text
        found = []
        for i, (text, ws, sentence_tags) in enumerate(zip(texts, words, tags)):
            for start, end in bio_to_spans(sentence_tags):
                char_start, char_end = ws[start][1], ws[end - 1][2]
                found.append({"index": i, "text": text, "aspect": text[char_start:char_end],
                              "start": char_start, "end": char_end})

        # 3) The judge gives each aspect a sentiment and a confidence (probability)
        results: list[list[dict]] = [[] for _ in texts]
        if not found:
            return results, tags
        dataset = SentimentDataset(found, self.tokenizer, self.max_length)
        for indices, batch in batches(dataset, lambda b: pad_batch(b, self.tokenizer.pad_token_id)):
            logits = self.classifier(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))
            probabilities = torch.softmax(logits, dim=-1).cpu()
            for row, j in enumerate(indices):
                best = int(probabilities[row].argmax())
                item = found[j]
                results[item["index"]].append({
                    "aspect": item["aspect"],
                    "start": item["start"],
                    "end": item["end"],
                    "sentiment": ID2POL[best],
                    "confidence": round(float(probabilities[row, best]), 4),
                    "probabilities": {ID2POL[k]: round(float(probabilities[row, k]), 4) for k in ID2POL},
                })
        return results, tags
