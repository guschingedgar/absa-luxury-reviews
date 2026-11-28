"""Advanced: a JOINT multi-task model.

One shared BERT encoder, two heads trained together:
* a token head that predicts aspect spans (BIO), and
* a sentiment head that predicts the polarity of each predicted span
  (e.g. from the mean of the span's token vectors).

Loss = loss_extraction + lambda * loss_sentiment   (lambda in configs/config.yaml)

The research question for the report: does sharing the encoder help compared
with the pipeline in models/baseline.py, especially on multi-aspect sentences?
"""

from __future__ import annotations

import torch
from torch import nn


class JointABSA(nn.Module):
    """Shared encoder + extraction head + span-sentiment head."""

    def __init__(self, encoder_name: str, dropout: float = 0.1) -> None:
        super().__init__()
        # TODO (week 2): encoder, token head (3 BIO labels), span sentiment head (3 polarities).
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        span_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return {"bio_logits": ..., "sentiment_logits": ...}."""
        raise NotImplementedError
