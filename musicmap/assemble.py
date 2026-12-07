"""Assemble per-album artifacts into flat matrices for the map/analysis."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .store import album_paths, load_album_artifacts
from .util import (
    LOGGER_NAME,
    atomic_write_json,
    ensure_dir,
    iso_now,
    read_jsonl,
    write_jsonl,
)

log = logging.getLogger(f"{LOGGER_NAME}.assemble")


def assemble(cfg: Config) -> dict[str, Any]:
    catalog = read_jsonl(cfg.catalog_path)
    if not catalog:
        raise FileNotFoundError(
            f"No catalog at {cfg.catalog_path}; run `resolve` first"
        )

    album_rows: list[dict[str, Any]] = []
    track_rows: list[dict[str, Any]] = []
    album_release: list[np.ndarray] = []
    album_style: list[np.ndarray] = []
    album_genres: list[np.ndarray] = []
    track_release: list[np.ndarray] = []
    track_style: list[np.ndarray] = []
    track_genres: list[np.ndarray] = []
    missing: list[str] = []

    for album in catalog:
        paths = album_paths(cfg, album["spotify_album_id"])
        if not paths.complete():
            missing.append(album["spotify_album_id"])
            continue
        metadata, arrays = load_album_artifacts(paths)
        if not metadata or arrays is None:
            missing.append(album["spotify_album_id"])
            continue

        album_rows.append(
            {
                "spotify_album_id": metadata.get("spotify_album_id"),
                "artist": metadata.get("artist"),
                "album": metadata.get("album"),
                "release_date": metadata.get("release_date"),
                "year": metadata.get("year"),
                "total_tracks": metadata.get("total_tracks"),
                "match_quality": metadata.get("match_quality"),
                "yt_album_title": metadata.get("yt_album_title"),
                "tracks_embedded": metadata.get("tracks_embedded"),
                "tracks_expected": metadata.get("tracks_expected"),
                "diversity": metadata.get("diversity"),
                "top_styles": metadata.get("top_styles"),
                "patch_hop": metadata.get("patch_hop"),
                "album_dir": _relative(paths.root, cfg.data_dir),
            }
        )
        album_release.append(arrays["release_vec"])
        album_style.append(arrays["style_vec"])
        album_genres.append(arrays["genre400"])

        embedded_tracks = [
            track for track in metadata.get("tracks") or [] if track.get("embedded")
        ]
        for rank, track in enumerate(embedded_tracks):
            track_rows.append(
                {
                    "album_id": metadata.get("spotify_album_id"),
                    "artist": metadata.get("artist"),
                    "album": metadata.get("album"),
                    "match_quality": metadata.get("match_quality"),
                    "position": track.get("position"),
                    "disc_number": track.get("disc_number"),
                    "track_number": track.get("track_number"),
                    "title": track.get("title"),
                    "video_id": track.get("video_id"),
                    "duration_s": track.get("duration_s"),
                    "spotify_track_id": track.get("spotify_track_id"),
                    "spotify_title": track.get("spotify_title"),
                    "album_index": len(album_rows) - 1,
                    "track_index": len(track_rows),
                }
            )
            track_release.append(arrays["track_release"][rank])
            track_style.append(arrays["track_style"][rank])
            track_genres.append(arrays["track_genre400"][rank])

    if not album_rows:
        raise RuntimeError(
            f"No complete albums under {cfg.albums_dir}; run `run` first"
        )

    output = ensure_dir(cfg.assembled_dir)
    write_jsonl(output / "albums.jsonl", album_rows)
    write_jsonl(output / "tracks.jsonl", track_rows)
    _save_npy(output / "album_release.npy", np.stack(album_release))
    _save_npy(output / "album_style.npy", np.stack(album_style))
    _save_npy(output / "album_genre400.npy", np.stack(album_genres))
    _save_npy(output / "track_release.npy", np.stack(track_release))
    _save_npy(output / "track_style.npy", np.stack(track_style))
    _save_npy(output / "track_genre400.npy", np.stack(track_genres))
    atomic_write_json(
        output / "album_ids.json",
        [row["spotify_album_id"] for row in album_rows],
    )

    manifest = {
        "generated_at": iso_now(),
        "albums": len(album_rows),
        "tracks": len(track_rows),
        "missing_albums": missing,
        "dimensions": {
            "release": int(album_release[0].shape[0]),
            "style": int(album_style[0].shape[0]),
            "genres": int(album_genres[0].shape[0]),
        },
        "patch_hop": int(album_rows[0].get("patch_hop") or 0),
    }
    atomic_write_json(output / "manifest.json", manifest)
    log.info(
        "Assembled %d albums and %d tracks into %s",
        len(album_rows),
        len(track_rows),
        output,
    )
    return manifest


def _save_npy(path: Path, array: np.ndarray) -> None:
    ensure_dir(path.parent)
    handle, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        with open(tmp_name, "wb") as stream:
            np.save(stream, array.astype(np.float32, copy=False))
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)
