"""Run every experiment config with every seed, one after the other.

Runs that already have a metrics.json are skipped, so if Colab disconnects
in the middle, running this again simply continues where it stopped.

Usage:
    python -m src.run_experiments --output-dir /content/drive/MyDrive/absa-luxury-reviews/outputs
    python -m src.run_experiments --configs configs/experiments/joint_bert_laptops.yaml --seeds 42
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXPERIMENTS_DIR = Path("configs/experiments")


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Run all experiments over several seeds")
    parser.add_argument("--configs", nargs="+", help="config files (default: all in configs/experiments)")
    parser.add_argument("--seeds", nargs="+", type=int, help="seeds (default: seeds_for_significance in each config)")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Build the list of (config, seed) runs and launch the missing ones."""
    args = parse_args(argv)
    config_paths = [Path(p) for p in args.configs] if args.configs else sorted(EXPERIMENTS_DIR.glob("*.yaml"))

    runs = []
    for path in config_paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        for seed in args.seeds or cfg["seeds_for_significance"]:
            done = (Path(args.output_dir) / cfg["run_name"] / f"seed_{seed}" / "metrics.json").exists()
            runs.append((path, cfg["run_name"], seed, done))

    todo = [run for run in runs if not run[3]]
    print(f"{len(runs)} runs in total, {len(runs) - len(todo)} already done, {len(todo)} to do.\n")

    for number, (path, name, seed, _) in enumerate(todo, start=1):
        print(f"===== [{number}/{len(todo)}] {name} | seed {seed} =====", flush=True)
        started = time.time()
        # Each run is a separate process, so GPU memory is fully freed between runs
        result = subprocess.run([
            sys.executable, "-m", "src.training",
            "--config", str(path), "--seed", str(seed), "--output-dir", args.output_dir,
        ])
        status = "done" if result.returncode == 0 else f"FAILED (code {result.returncode})"
        print(f"===== {name} | seed {seed}: {status} in {(time.time() - started) / 60:.1f} min =====\n", flush=True)


if __name__ == "__main__":
    main()
