"""Advanced: a JOINT multi-task model (the "one assistant doing both jobs").

One shared BERT encoder reads the review once. Two small heads sit on top:

* the tagging head labels every piece O / B-ASP / I-ASP (finds the aspects),
* the sentiment head gives a polarity to each aspect span, using the average
  of the vectors of the pieces inside that span.

Both heads are trained together with one combined loss:
    loss = loss_tagging + lambda * loss_sentiment     (lambda in the config)

Because the encoder is shared, what it learns for one job can help the other.
The research question: does this beat the two separate specialists of the
pipeline (models/baseline.py), especially on sentences with several aspects?

During training the sentiment head is given the CORRECT spans; at prediction
time it is given the spans the tagging head found.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig

from models.utils import load_encoder


class JointABSA(nn.Module):
    """Shared encoder + tagging head + span sentiment head."""

    def __init__(
        self,
        encoder: str | PretrainedConfig,
        num_tags: int = 3,
        num_polarities: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = load_encoder(encoder)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.tagger = nn.Linear(hidden_size, num_tags)
        self.sentiment = nn.Linear(hidden_size, num_polarities)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run the shared encoder: one vector per piece, shape (batch, pieces, hidden)."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.dropout(hidden)

    def tag(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tagging head: scores for O / B-ASP / I-ASP, shape (batch, pieces, 3)."""
        return self.tagger(hidden)

    def classify_spans(self, hidden: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
        """Sentiment head: one polarity score vector per span.

        Args:
            hidden: Encoder output, shape (batch, pieces, hidden).
            spans: Shape (num_spans, 3). Each row is
                (sentence index in the batch, first piece, last piece + 1).

        Returns:
            Scores of shape (num_spans, 3).
        """
        if len(spans) == 0:
            return hidden.new_zeros((0, self.sentiment.out_features))
        # Average the vectors of the pieces inside each span
        span_vectors = torch.stack([hidden[b, start:end].mean(dim=0) for b, start, end in spans.tolist()])
        return self.sentiment(span_vectors)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        spans: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return {"bio_logits": (batch, pieces, 3), "sentiment_logits": (num_spans, 3)}."""
        hidden = self.encode(input_ids, attention_mask)
        if spans is None:
            spans = torch.zeros((0, 3), dtype=torch.long)
        return {"bio_logits": self.tag(hidden), "sentiment_logits": self.classify_spans(hidden, spans)}
