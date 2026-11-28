"""Training entry point.

Usage (once the models are written):
    python -m src.training --config configs/config.yaml --model pipeline
    python -m src.training --config configs/config.yaml --model joint

Plan for this file (week 1):
1. read the YAML config, call models.utils.set_seed
2. load data/processed/*.jsonl, tokenize, align BIO labels to sub-words
   (label only the first sub-word of each word, use -100 for the others)
3. AdamW + linear warmup schedule, train for `epochs`, keep the best epoch
   on a validation split carved out of the training set (never tune on test!)
4. save the checkpoint to outputs/<run_name>/ and the metrics as JSON
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description="Train an ABSA model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["pipeline", "joint"], default="pipeline")
    parser.add_argument("--seed", type=int, default=None, help="override config seed")
    return parser.parse_args()


def main() -> None:
    """Train the selected model."""
    args = parse_args()
    raise NotImplementedError(f"Training for '{args.model}' not written yet (week 1-2).")


if __name__ == "__main__":
    main()
