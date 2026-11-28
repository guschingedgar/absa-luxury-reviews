"""Download the SemEval-2014 Task 4 (ABSA) datasets into ``data/raw/``.

The official files (Pontiki et al., 2014) are mirrored in many research repos.
We pin one public mirror and check every file against a SHA-256 checksum, so
everyone who runs this script gets exactly the same data.

Usage:
    python data/scripts/download_semeval14.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/shenwzh3/RGAT-ABSA/master/data/semeval14"

# local file name -> (remote file name, expected sha256)
FILES: dict[str, tuple[str, str]] = {
    "laptops_train.xml": (
        "Laptop_Train_v2.xml",
        "efec2ed73b4efb83b47c697114d800149c558118884afa80362a6e975ba7248c",
    ),
    "laptops_test.xml": (
        "Laptops_Test_Gold.xml",
        "aa3a30c9dd7e0eacf9b69e898eb4118a36c1b4f391a30a08dfc41a38d8b8745b",
    ),
    "restaurants_train.xml": (
        "Restaurants_Train_v2.xml",
        "223601da1bded6caa4ef9cf91a7007578141ca6d8ed50d5a5c217565f89d2fc5",
    ),
    "restaurants_test.xml": (
        "Restaurants_Test_Gold.xml",
        "f21509cfa37e16534cd5b2da043be487355b64ef48fe8d6aaacaeca6b49cc0fb",
    ),
}

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_all(raw_dir: Path = RAW_DIR) -> None:
    """Download every file in ``FILES`` (skipping valid existing ones) and verify it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for local_name, (remote_name, expected) in FILES.items():
        target = raw_dir / local_name
        if target.exists() and sha256(target) == expected:
            print(f"[ok]   {local_name} (already downloaded)")
            continue
        print(f"[get]  {local_name}")
        urllib.request.urlretrieve(f"{MIRROR}/{remote_name}", target)
        if sha256(target) != expected:
            target.unlink()
            sys.exit(f"[fail] checksum mismatch for {local_name}, file removed")
        print(f"[ok]   {local_name}")


if __name__ == "__main__":
    download_all()
