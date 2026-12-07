"""Album worker: download tracks, embed them, aggregate, persist artifacts.

Runs inside a process pool; one album per task. TensorFlow/Essentia is imported
lazily so a pool of idle workers costs nothing and so the parent process (which
never embeds) stays light.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .audio import decode_audio
from .config import Config
from .download import cleanup_audio, download_track, find_audio
from .embed import (
    Embedders,
    aggregate_tracks,
    album_diversity,
    get_embedders,
    load_classes,
    mean_album_scores,
    top_styles,
)
from .store import album_paths, load_npz, save_album_artifacts, save_npz_atomic
from .util import LOGGER_NAME, iso_now, read_json

log = logging.getLogger(f"{LOGGER_NAME}.worker")

STATUS_DONE = "done"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUS_UNMATCHED = "unmatched"
STATUS_SKIPPED = "skipped"


def process_album(config: Config, album: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    album_id = album["spotify_album_id"]
    paths = album_paths(config, album_id)
    
    expected = [
        track for track in (album.get("tracks") or []) if track.get("video_id")
    ]

    result: dict[str, Any] = {
        "spotify_album_id": album_id,
        "artist": album.get("artist"),
        "album": album.get("album"),
        "match_quality": album.get("match_quality"),
        "status": STATUS_FAILED,
        "tracks_expected": len(expected),
        "tracks_embedded": 0,
        "elapsed_s": 0.0,
        "error": None,
        "album_dir": str(paths.root),
    }

    if not expected:
        result["status"] = STATUS_UNMATCHED
        result["error"] = "album has no downloadable tracks"
        result["elapsed_s"] = round(time.perf_counter() - started, 3)
        return result

    if paths.is_done() and not config.force:
        result["status"] = STATUS_SKIPPED
        result["tracks_embedded"] = _metadata_track_count(paths.album_json)
        result["elapsed_s"] = 0.0
        return result

    if config.force:
        cleanup_audio(paths.audio)

    paths.root.mkdir(parents=True, exist_ok=True)
    paths.audio.mkdir(parents=True, exist_ok=True)

    pending = [
        track
        for track in expected
        if config.force or not paths.track_npz(_position(track)).exists()
    ]
    downloaded, download_errors = _download_all(config, pending, paths.audio)

    embedders: Embedders | None = None
    track_arrays: list[np.ndarray] = []
    style_arrays: list[np.ndarray] = []
    genre_arrays: list[np.ndarray] = []
    track_records: list[dict[str, Any]] = []
    failures: list[str] = list(download_errors)

    for track in expected:
        position = _position(track)
        video_id = track["video_id"]
        npz_path = paths.track_npz(position)
        resumed = False
        release_vec: np.ndarray | None = None
        style_vec: np.ndarray | None = None
        track_scores: np.ndarray | None = None
        patch_counts: dict[str, int] = {}
        timings: dict[str, float] = {}
        decoded_s: float | None = None

        try:
            if npz_path.exists() and not config.force:
                stored = load_npz(npz_path)
                if int(stored.get("patch_hop", -1)) == int(config.patch_hop):
                    release_vec = stored["release_vec"]
                    style_vec = stored["style_vec"]
                    track_scores = stored["track_scores"]
                    patch_counts = {
                        "release": int(stored.get("release_patches", 0)),
                        "style": int(stored.get("style_patches", 0)),
                    }
                    resumed = True

            if not resumed:
                audio_path = downloaded.get(video_id) or find_audio(paths.audio, video_id)
                if audio_path is None:
                    failures.append(f"track {position}: audio missing")
                    continue
                audio = decode_audio(audio_path)
                if embedders is None:
                    embedders = get_embedders(config)
                output = embedders.run(audio)
                release_vec = output["release_vec"]
                style_vec = output["style_vec"]
                track_scores = output["track_scores"]
                patch_counts = output["patch_counts"]
                timings = {key: round(value, 3) for key, value in output["timings"].items()}
                decoded_s = round(len(audio) / 16000.0, 2)
                save_npz_atomic(
                    npz_path,
                    release_vec=release_vec,
                    style_vec=style_vec,
                    track_scores=track_scores,
                    patch_hop=np.array(config.patch_hop, dtype=np.int32),
                    release_patches=np.array(patch_counts["release"], dtype=np.int32),
                    style_patches=np.array(patch_counts["style"], dtype=np.int32),
                )
        except Exception as error:  # noqa: BLE001 - one bad track must not kill the album
            failures.append(f"track {position}: {error}")
            log.warning("%s track %s failed: %s", album.get("album"), position, error)
            continue

        track_records.append(
            {
                **_track_identity(track, position),
                "embedded": True,
                "resumed": resumed,
                "timings": timings,
                "patch_counts": patch_counts,
                "decoded_s": decoded_s,
            }
        )
        track_arrays.append(np.asarray(release_vec, dtype=np.float32))
        style_arrays.append(np.asarray(style_vec, dtype=np.float32))
        genre_arrays.append(np.asarray(track_scores, dtype=np.float32))

    embedded = len(track_arrays)
    result["tracks_embedded"] = embedded
    result["elapsed_s"] = round(time.perf_counter() - started, 3)

    if embedded == 0:
        result["status"] = STATUS_FAILED
        result["error"] = "; ".join(failures[:5]) or "no track could be embedded"
        return result

    release_matrix = np.stack(track_arrays)
    style_matrix = np.stack(style_arrays)
    genre_matrix = np.stack(genre_arrays)
    release_vec = aggregate_tracks(release_matrix)
    style_vec = aggregate_tracks(style_matrix)
    genre400 = mean_album_scores(genre_matrix)
    diversity = album_diversity(release_matrix, release_vec)

    classes = embedders.classes if embedders is not None else load_classes(config.metadata_path)
    status = STATUS_DONE if embedded == len(expected) else STATUS_PARTIAL

    metadata = {
        **_album_identity(album),
        "status": status,
        "tracks_expected": len(expected),
        "tracks_embedded": embedded,
        "tracks": track_records,
        "failures": failures,
        "diversity": round(diversity, 6),
        "top_styles": top_styles(genre400, classes),
        "patch_hop": config.patch_hop,
        "elapsed_s": result["elapsed_s"],
        "finished_at": iso_now(),
    }
    arrays = {
        "release_vec": release_vec,
        "style_vec": style_vec,
        "genre400": genre400,
        "track_release": release_matrix,
        "track_style": style_matrix,
        "track_genre400": genre_matrix,
    }
    save_album_artifacts(paths, metadata, arrays)

    if status == STATUS_DONE and not config.keep_audio:
        cleanup_audio(paths.audio)

    result["status"] = status
    if failures:
        result["error"] = "; ".join(failures[:5])
    log.info(
        "%s %s — %d/%d tracks in %.1fs",
        status,
        album.get("album"),
        embedded,
        len(expected),
        result["elapsed_s"],
    )
    return result


def _download_all(
    config: Config,
    tracks: list[dict[str, Any]],
    audio_dir: Path,
) -> tuple[dict[str, Path], list[str]]:
    downloaded: dict[str, Path] = {}
    errors: list[str] = []
    if not tracks:
        return downloaded, errors
    workers = max(1, min(config.download_workers, len(tracks)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dl") as pool:
        futures = {
            pool.submit(download_track, config, track["video_id"], audio_dir): track
            for track in tracks
        }
        for future in as_completed(futures):
            track = futures[future]
            try:
                downloaded[track["video_id"]] = future.result()
            except Exception as error:  # noqa: BLE001
                errors.append(f"download {track['video_id']}: {error}")
    return downloaded, errors


def _position(track: dict[str, Any]) -> int:
    try:
        return int(track.get("position") or 0)
    except (TypeError, ValueError):
        return 0


def _track_identity(track: dict[str, Any], position: int) -> dict[str, Any]:
    return {
        "position": position,
        "disc_number": track.get("disc_number"),
        "track_number": track.get("track_number"),
        "title": track.get("title"),
        "video_id": track.get("video_id"),
        "duration_s": track.get("duration_s"),
        "spotify_track_id": track.get("spotify_track_id"),
        "spotify_title": track.get("spotify_title"),
    }


def _album_identity(album: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "spotify_album_id",
        "spotify_artist_id",
        "artist",
        "album",
        "release_date",
        "year",
        "total_tracks",
        "album_type",
        "yt_album_browse_id",
        "yt_album_title",
        "yt_album_year",
        "yt_track_count",
        "match_quality",
        "match_reason",
        "coverage",
    )
    return {key: album.get(key) for key in keep if key in album}


def _metadata_track_count(album_json: Path) -> int:
    payload = read_json(album_json, default={})
    try:
        return int(payload.get("tracks_embedded") or 0)
    except (AttributeError, TypeError, ValueError):
        return 0
