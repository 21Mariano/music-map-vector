#!/usr/bin/env python3
"""Compare audio files with Essentia Discogs-EffNet embeddings.

Scans ``tests/music/comparisons/`` and groups the files by song: the file stem
minus its variant suffix, so ``levels-1`` and ``levels-2`` form the group
``levels``. For every pair inside a group it reports the cosine of the
full-track embeddings and the cosine of the head-aligned mean embeddings.

For each file:
  - audio -> 16 kHz mono -> 2 s patches -> 1280-d embeddings
  - patches are L2-normalized, then averaged into a track embedding
  - the track embedding is L2-normalized again

Writes ``tests/music/comparisons-results/comparisons.csv``.

Usage (works from any working directory):
    .venv/bin/python tests/compare_embeddings.py
    .venv/bin/python tests/compare_embeddings.py --model style --max-seconds 180
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from essentia.standard import MonoLoader, TensorflowPredictEffnetDiscogs

BASE_DIR = Path(__file__).resolve().parent  # tests/
AUDIO_DIR = BASE_DIR / "music" / "comparisons"
RESULTS_DIR = BASE_DIR / "music" / "comparisons-results"

MODELS = {
    "release": BASE_DIR / "models" / "discogs_release_embeddings-effnet-bs64-1.pb",
    "style": BASE_DIR / "models" / "discogs-effnet-bs64-1.pb",
}

AUDIO_EXTENSIONS = {
    ".mp3",
    ".flac",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".aiff",
    ".aif",
}

SOURCE_TAGS = {"yt", "youtube", "spotify", "sc", "soundcloud", "bandcamp", "local", "dl"}
# "no" is peeled only so that "song-no-yt" groups with "song-yt"; it is not a source tag.
VARIANT_TAGS = SOURCE_TAGS | {"no"}

SAMPLE_RATE = 16000


def load_audio(path: Path, max_seconds: float) -> tuple[np.ndarray, float]:
    """Decode to 16 kHz mono. Returns (samples, full duration in seconds)."""
    audio = MonoLoader(filename=str(path), sampleRate=SAMPLE_RATE, resampleQuality=4)()
    full_duration = len(audio) / SAMPLE_RATE
    if max_seconds > 0:
        audio = audio[: int(max_seconds * SAMPLE_RATE)]
    return audio, full_duration


def embed(model, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (row-normalized patches, normalized mean embedding)."""
    patches = np.asarray(model(audio), dtype=np.float64)
    if patches.size == 0:
        raise ValueError("model returned no patches")

    norms = np.linalg.norm(patches, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    patches = patches / norms

    mean = patches.mean(axis=0)
    mean_norm = np.linalg.norm(mean)
    if mean_norm > 0:
        mean = mean / mean_norm
    return patches, mean


def mean_of_first(patches: np.ndarray, n: int) -> np.ndarray:
    mean = patches[:n].mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def intra_cosine(patches: np.ndarray) -> float:
    """Mean cosine between distinct patches of the same file."""
    n = len(patches)
    if n < 2:
        return float("nan")
    sim = patches @ patches.T
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else float("nan")


def split_group(stem: str) -> tuple[str, str]:
    """Split a file stem into (group base, variant label)."""

    normalized = stem.replace("(", "-").replace(")", "-")
    tokens = [t for t in re.split(r"[-_\s]+", normalized) if t]
    variant: list[str] = []

    while tokens and tokens[-1].lower() in VARIANT_TAGS:
        variant.insert(0, tokens.pop())

    if tokens and tokens[-1].isdigit():
        variant.insert(0, tokens.pop())

    base = "-".join(tokens) or stem

    return base, "-".join(variant)


def collect_files() -> list[Path]:
    """Return the audio files in AUDIO_DIR, sorted case-insensitively."""
    return sorted(
        (p for p in AUDIO_DIR.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def build_groups(files: list[Path]) -> list[list[tuple[str, str, Path]]]:
    """Group (base, variant, path) entries, sorted by base then by variant."""
    buckets: dict[str, list[tuple[str, str, Path]]] = {}
    for path in files:
        base, variant = split_group(path.stem)
        buckets.setdefault(base.lower(), []).append((base, variant, path))

    groups = list(buckets.values())
    for members in groups:
        members.sort(key=lambda member: (member[1].lower(), member[2].name.lower()))
    groups.sort(key=lambda members: members[0][0].lower())
    return groups


def write_csv(
    groups: list[list[tuple[str, str, Path]]],
    embeddings: dict[Path, np.ndarray],
) -> tuple[Path, int]:
    """Write one row per unordered pair. Returns (path, row count).

    Cosine is symmetric, so each pair is stored once: the diagonal is
    meaningless and the mirrored direction would duplicate every value.
    """
    rows: list[list[str]] = []
    for members in groups:
        for position, (_, _, left) in enumerate(members):
            for _, _, right in members[position + 1 :]:
                score = cosine(embeddings[left], embeddings[right])
                rows.append([left.stem, right.stem, f"{score:.4f}"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "comparisons.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["song_a", "song_b", "cosine"])
        writer.writerows(rows)
    return csv_path, len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="release")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="truncate each file to N seconds (0 = full file)",
    )
    args = parser.parse_args()

    if not AUDIO_DIR.is_dir():
        print(f"audio directory not found: {AUDIO_DIR}", file=sys.stderr)
        return 1

    files = collect_files()
    if not files:
        print(f"no audio files found in {AUDIO_DIR}", file=sys.stderr)
        print(
            f"supported extensions: {', '.join(sorted(AUDIO_EXTENSIONS))}",
            file=sys.stderr,
        )
        return 1

    groups = build_groups(files)

    print(f"model: {MODELS[args.model]}")
    print(f"files: {len(files)}")
    print(f"groups: {len(groups)}\n")

    model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(MODELS[args.model]), output="PartitionedCall:1"
    )

    embeddings: dict[Path, np.ndarray] = {}
    patches_by_file: dict[Path, np.ndarray] = {}
    intra: dict[Path, float] = {}

    for path in files:
        audio, duration = load_audio(path, args.max_seconds)
        patches, mean = embed(model, audio)
        embeddings[path] = mean
        patches_by_file[path] = patches
        intra[path] = intra_cosine(patches)
        used = min(duration, args.max_seconds) if args.max_seconds > 0 else duration
        print(
            f"{path.stem:30s} {duration:7.1f}s used={used:7.1f}s "
            f"patches={len(patches):5d} intra={intra[path]:.3f}"
        )

    print("\npairs")
    for members in groups:
        base = members[0][0]
        if len(members) == 1:
            print(f'group "{base}": only 1 file, no comparison')
            continue
        for position, (_, _, left) in enumerate(members):
            for _, _, right in members[position + 1 :]:
                shared = min(len(patches_by_file[left]), len(patches_by_file[right]))
                head = cosine(
                    mean_of_first(patches_by_file[left], shared),
                    mean_of_first(patches_by_file[right], shared),
                )
                full = cosine(embeddings[left], embeddings[right])
                print(f"{left.stem} vs {right.stem}   full={full:.4f}  head={head:.4f}")

    csv_path, row_count = write_csv(groups, embeddings)
    print(f"\nwrote {csv_path} ({row_count} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
