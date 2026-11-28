"""Baseline: a two-stage PIPELINE (the "team of two specialists").

Stage 1 - AspectExtractor ("the highlighter"): reads a review and labels every
          word O / B-ASP / I-ASP, i.e. finds the aspects.
Stage 2 - AspectSentimentClassifier ("the judge"): reads the review together
          with ONE aspect, as "[CLS] review [SEP] aspect [SEP]", and says
          positive / negative / neutral for that aspect.

Both are the same recipe: a pre-trained BERT encoder that turns each piece of
text into a vector of numbers (its "understanding" of that piece in context),
plus one small linear layer on top that turns vectors into label scores.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig

from models.utils import load_encoder


class AspectExtractor(nn.Module):
    """BERT + a linear layer applied to EVERY piece -> BIO label scores."""

    def __init__(
        self, encoder: str | PretrainedConfig, num_labels: int = 3, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.encoder = load_encoder(encoder)
        hidden_size = self.encoder.config.hidden_size  # 768 for bert-base
        self.dropout = nn.Dropout(dropout)  # randomly hides values in training, against overfitting
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, seq_len, num_labels)."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(hidden))


class AspectSentimentClassifier(nn.Module):
    """BERT reading the (review, aspect) pair -> one polarity from the [CLS] vector."""

    def __init__(
        self, encoder: str | PretrainedConfig, num_labels: int = 3, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.encoder = load_encoder(encoder)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, num_labels)."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_vector = hidden[:, 0]  # position 0 is [CLS], BERT's summary of the whole pair
        return self.classifier(self.dropout(cls_vector))
