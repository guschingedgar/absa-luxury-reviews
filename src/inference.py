"""Run a trained model on new text (used by app.py and the luxury-review analysis).

Target interface:
    predictor = ABSAPredictor.from_checkpoint("outputs/best")
    predictor.predict("The leather is gorgeous but the stitching came apart.")
    -> [{"aspect": "leather", "start": 4, "end": 11, "sentiment": "positive", "confidence": 0.97},
        {"aspect": "stitching", "start": 32, "end": 41, "sentiment": "negative", "confidence": 0.93}]
"""

from __future__ import annotations

from pathlib import Path


class ABSAPredictor:
    """Wraps a trained model + tokenizer behind a simple predict() call."""

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "ABSAPredictor":
        """Load model weights, tokenizer and config from a run folder."""
        raise NotImplementedError

    def predict(self, text: str) -> list[dict]:
        """Return the aspects found in `text`, each with a sentiment and a confidence."""
        raise NotImplementedError
