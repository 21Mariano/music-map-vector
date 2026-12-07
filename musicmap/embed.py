"""Essentia embedding passes and vector aggregation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .util import LOGGER_NAME

log = logging.getLogger(f"{LOGGER_NAME}.embed")

RELEASE_MODEL = "discogs_release_embeddings-effnet-bs64-1.pb" # embedding model for release vectors
STYLE_MODEL = "discogs-effnet-bs64-1.pb" # embedding model for style vectors
GENRE_HEAD = "genre_discogs400-discogs-effnet-1.pb" # classification head for 400-class genre predictions
GENRE_INPUT = "serving_default_model_Placeholder"
GENRE_OUTPUT = "PartitionedCall:0"
EMBEDDING_OUTPUT = "PartitionedCall:1"


class EmbedderError(RuntimeError):
    pass


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        norm = float(np.linalg.norm(matrix))
        return matrix / norm if norm > 0 else matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def aggregate_patches(patches: np.ndarray) -> np.ndarray:
    """Per-patch L2 -> mean -> L2 (the track vector)."""
    if patches.size == 0:
        raise EmbedderError("Cannot aggregate an empty patch matrix")
    normalized = l2_normalize_rows(patches)
    mean = normalized.mean(axis=0)
    return l2_normalize_rows(mean).astype(np.float32, copy=False)


def aggregate_tracks(track_vectors: np.ndarray) -> np.ndarray:
    """Mean of track vectors -> L2 (the album vector)."""
    if track_vectors.size == 0:
        raise EmbedderError("Cannot aggregate an empty track matrix")
    mean = np.asarray(track_vectors, dtype=np.float32).mean(axis=0)
    return l2_normalize_rows(mean).astype(np.float32, copy=False)


def album_diversity(track_vectors: np.ndarray, album_vector: np.ndarray) -> float:
    vectors = l2_normalize_rows(track_vectors)
    album = l2_normalize_rows(album_vector)
    cosines = vectors @ album
    return float(np.mean(1.0 - cosines))


def mean_track_scores(patch_scores: np.ndarray) -> np.ndarray:
    if patch_scores.size == 0:
        raise EmbedderError("Cannot aggregate empty genre scores")
    return np.asarray(patch_scores, dtype=np.float32).mean(axis=0)


def mean_album_scores(track_scores: np.ndarray) -> np.ndarray:
    return np.asarray(track_scores, dtype=np.float32).mean(axis=0)


def top_styles(profile: np.ndarray, classes: list[str], top_k: int = 10) -> list[dict[str, Any]]:
    if profile.size == 0:
        return []
    order = np.argsort(profile)[::-1][: min(top_k, len(classes))]
    return [
        {"style": classes[index] if index < len(classes) else str(index), "score": round(float(profile[index]), 5)}
        for index in order
    ]


class Embedders:
    """Both checkpoints plus the 400-class head, loaded once per process."""

    def __init__(self, models_dir: Path, metadata_path: Path, patch_hop: int = 128):
        from essentia.standard import (  # local import: avoids TF init in pure tests
            TensorflowPredict2D,
            TensorflowPredictEffnetDiscogs,
        )

        release_path = models_dir / RELEASE_MODEL
        style_path = models_dir / STYLE_MODEL
        head_path = models_dir / GENRE_HEAD
        for path in (release_path, style_path, head_path, metadata_path):
            if not path.exists():
                raise EmbedderError(f"Missing model asset: {path}")

        self.patch_hop = patch_hop
        self._release = TensorflowPredictEffnetDiscogs(
            graphFilename=str(release_path),
            output=EMBEDDING_OUTPUT,
            patchHopSize=patch_hop,
        )
        self._style = TensorflowPredictEffnetDiscogs(
            graphFilename=str(style_path),
            output=EMBEDDING_OUTPUT,
            patchHopSize=patch_hop,
        )
        self._head = TensorflowPredict2D(
            graphFilename=str(head_path),
            input=GENRE_INPUT,
            output=GENRE_OUTPUT,
        )
        with metadata_path.open(encoding="utf-8") as stream:
            self.classes = json.load(stream)["classes"]

    def run(self, audio: np.ndarray) -> dict[str, Any]:
        timings: dict[str, float] = {}

        start = time.perf_counter()
        release_patches = np.asarray(self._release(audio), dtype=np.float32)
        timings["release_s"] = time.perf_counter() - start 

        start = time.perf_counter()
        style_patches = np.asarray(self._style(audio), dtype=np.float32)
        timings["style_s"] = time.perf_counter() - start

        if release_patches.size == 0 or style_patches.size == 0:
            raise EmbedderError(
                "Model returned no patches (track too short for one patch); "
                f"release={release_patches.shape} style={style_patches.shape}"
            )

        start = time.perf_counter()
        patch_scores = np.asarray(self._head(style_patches), dtype=np.float32)
        timings["head_s"] = time.perf_counter() - start

        return {
            "release_vec": aggregate_patches(release_patches),
            "style_vec": aggregate_patches(style_patches),
            "track_scores": mean_track_scores(patch_scores),
            "patch_counts": {
                "release": int(release_patches.shape[0]),
                "style": int(style_patches.shape[0]),
            },
            "timings": timings,
        }


_EMBEDDERS: Embedders | None = None


def get_embedders(cfg: Config) -> Embedders:
    global _EMBEDDERS

    if _EMBEDDERS is None or _EMBEDDERS.patch_hop != cfg.patch_hop:
        _EMBEDDERS = Embedders(cfg.models_dir, cfg.metadata_path, cfg.patch_hop)

    return _EMBEDDERS


def load_classes(metadata_path: Path) -> list[str]:
    with metadata_path.open(encoding="utf-8") as stream:
        return json.load(stream)["classes"]
