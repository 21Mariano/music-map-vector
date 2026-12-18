#!/usr/bin/env python3
"""Download the Essentia model checkpoints this project needs.

The .pb files are third-party assets from Essentia/MTG and are not versioned in
this repository. Run this script once after cloning:

    python scripts/fetch_models.py

Files already present with the expected size are left untouched. Downloads are
written to a .part file first and only renamed on a size match, so an interrupted
run never leaves a truncated checkpoint behind.

Model license: https://essentia.upf.edu/models/LICENSE
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "tests" / "models"
METADATA_PATH = REPO_ROOT / "tests" / "metadata.json"

EFFNET = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet"
GENRE = "https://essentia.upf.edu/models/classification-heads/genre_discogs400"

# (url, destination, expected size in bytes)
ASSETS = (
    (
        f"{EFFNET}/discogs-effnet-bs64-1.pb",
        MODELS_DIR / "discogs-effnet-bs64-1.pb",
        18_366_619,
    ),
    (
        f"{EFFNET}/discogs-effnet-bs64-1.json",
        MODELS_DIR / "discogs-effnet-bs64-1.json",
        14_983,
    ),
    (
        f"{EFFNET}/discogs_release_embeddings-effnet-bs64-1.pb",
        MODELS_DIR / "discogs_release_embeddings-effnet-bs64-1.pb",
        18_993_367,
    ),
    (
        f"{EFFNET}/discogs_release_embeddings-effnet-bs64-1.json",
        MODELS_DIR / "discogs_release_embeddings-effnet-bs64-1.json",
        2_197,
    ),
    (
        f"{GENRE}/genre_discogs400-discogs-effnet-1.pb",
        MODELS_DIR / "genre_discogs400-discogs-effnet-1.pb",
        2_057_977,
    ),
    # config.py reads the genre head metadata as tests/metadata.json.
    (
        f"{GENRE}/genre_discogs400-discogs-effnet-1.json",
        METADATA_PATH,
        14_951,
    ),
)


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else -1


def fetch(url: str, destination: Path, expected: int, force: bool = False) -> bool:
    """Download one asset. Returns True when bytes were written."""
    current = _size(destination)
    label = destination.relative_to(REPO_ROOT)

    if current == expected and not force:
        print(f"skip   {label} ({current:,} bytes)")
        return False

    if current != -1 and current != expected and not force:
        print(f"repair {label} (found {current:,}, expected {expected:,})")
    else:
        print(f"fetch  {label} ...", end="", flush=True)

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            with partial.open("wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
    except Exception as exc:  # network, TLS, HTTP errors
        partial.unlink(missing_ok=True)
        raise SystemExit(f"\nERROR: could not download {url}\n       {type(exc).__name__}: {exc}")

    size = partial.stat().st_size
    if size != expected:
        partial.unlink(missing_ok=True)
        raise SystemExit(
            f"\nERROR: {url}\n       returned {size:,} bytes, expected {expected:,}. "
            "The upstream model may have been updated; check the URL before retrying."
        )

    partial.replace(destination)
    print(f" ok ({size:,} bytes)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the Essentia model checkpoints into tests/models/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download every asset even when the local size already matches",
    )
    args = parser.parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for url, destination, expected in ASSETS:
        if fetch(url, destination, expected, force=args.force):
            downloaded += 1

    total = len(ASSETS)
    print(f"\n{downloaded} downloaded, {total - downloaded} already present ({total} total).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
