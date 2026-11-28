"""Small helpers shared by all models."""

from __future__ import annotations

import random

import numpy as np
import torch
from transformers import AutoModel, PretrainedConfig, PreTrainedModel


def set_seed(seed: int) -> None:
    """Make runs reproducible (needed for the significance tests over seeds)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use the GPU when available (Colab / school servers), else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters (shown in the demo, as the brief asks)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_encoder(encoder: str | PretrainedConfig) -> PreTrainedModel:
    """Load a pre-trained encoder by name (e.g. "bert-base-uncased").

    Passing a config instead builds a randomly initialised encoder with no
    download, which is what the unit tests use.
    """
    if isinstance(encoder, PretrainedConfig):
        return AutoModel.from_config(encoder)
    return AutoModel.from_pretrained(encoder)
