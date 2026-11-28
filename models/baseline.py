"""Baseline: a two-stage PIPELINE.

Stage 1 - Aspect extractor: a BERT encoder + a token-classification head that
          predicts O / B-ASP / I-ASP for every word.
Stage 2 - Sentiment classifier: a BERT encoder that reads the pair
          "[CLS] sentence [SEP] aspect [SEP]" and predicts positive /
          negative / neutral from the [CLS] vector.

Write this part yourself (the brief forbids copied model code). Useful pieces:
``transformers.AutoModel`` for the encoder, ``torch.nn.Linear`` for the heads,
and the tokenizer's ``word_ids()`` to align BIO tags with sub-word tokens.
"""

from __future__ import annotations

import torch
from torch import nn


class AspectExtractor(nn.Module):
    """BERT + linear layer over each token -> BIO tags."""

    def __init__(self, encoder_name: str, num_labels: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        # TODO (week 1): load the encoder and create the token classification head.
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, seq_len, num_labels)."""
        raise NotImplementedError


class AspectSentimentClassifier(nn.Module):
    """BERT sentence-pair model -> one of positive / negative / neutral."""

    def __init__(self, encoder_name: str, num_labels: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        # TODO (week 1): load the encoder and create the [CLS] classification head.
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, num_labels)."""
        raise NotImplementedError
