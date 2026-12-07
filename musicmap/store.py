"""On-disk artifacts and the per-album SQLite state."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .util import atomic_write_json, ensure_dir, read_json


@dataclass(frozen=True)
class AlbumPaths:
    root: Path
    audio: Path

    @property
    def album_json(self) -> Path:
        return self.root / "album.json"

    @property
    def album_npz(self) -> Path:
        return self.root / "album.npz"

    def track_npz(self, position: int) -> Path:
        return self.root / f"track_{position:03d}.npz"

    def track_npzs(self) -> list[Path]:
        return sorted(self.root.glob("track_*.npz"))

    def complete(self) -> bool:
        """Artifacts exist (a partial album also has them)."""
        return self.album_json.exists() and self.album_npz.exists()

    def is_done(self) -> bool:
        """Every expected track embedded and the album was finalized."""
        if not self.complete():
            return False
        metadata = read_json(self.album_json, default={})
        return isinstance(metadata, dict) and metadata.get("status") == "done"


def album_paths(cfg: Config, spotify_album_id: str) -> AlbumPaths:
    return AlbumPaths(
        root=cfg.album_dir(spotify_album_id),
        audio=cfg.album_audio_dir(spotify_album_id),
    )


def save_npz_atomic(path: Path, **arrays: Any) -> None:
    ensure_dir(path.parent)
    handle, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        with open(tmp_name, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_album_artifacts(paths: AlbumPaths) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    meta = read_json(paths.album_json)
    if not isinstance(meta, dict) or not paths.album_npz.exists():
        return meta if isinstance(meta, dict) else None, None
    return meta, load_npz(paths.album_npz)


def save_album_artifacts(
    paths: AlbumPaths,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    save_npz_atomic(paths.album_npz, **arrays)
    atomic_write_json(paths.album_json, metadata)


class StateDB:
    def __init__(self, path: Path):
        ensure_dir(path.parent)
        self._connection = sqlite3.connect(str(path), timeout=30)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS albums (
                spotify_album_id TEXT PRIMARY KEY,
                artist TEXT,
                album TEXT,
                match_quality TEXT,
                status TEXT NOT NULL,
                tracks_expected INTEGER,
                tracks_embedded INTEGER,
                elapsed_s REAL,
                error TEXT,
                started_at TEXT,
                finished_at TEXT
            )
            """
        )
        self._connection.commit()

    def start(self, album: dict[str, Any], started_at: str) -> None:
        self._connection.execute(
            """
            INSERT INTO albums (spotify_album_id, artist, album, match_quality, status,
                                tracks_expected, started_at)
            VALUES (?, ?, ?, ?, 'running', ?, ?)
            ON CONFLICT(spotify_album_id) DO UPDATE SET
                artist=excluded.artist,
                album=excluded.album,
                match_quality=excluded.match_quality,
                status='running',
                tracks_expected=excluded.tracks_expected,
                started_at=excluded.started_at,
                finished_at=NULL,
                error=NULL
            """,
            (
                album["spotify_album_id"],
                album.get("artist"),
                album.get("album"),
                album.get("match_quality"),
                album.get("downloadable_tracks"),
                started_at,
            ),
        )
        self._connection.commit()

    def finish(self, result: dict[str, Any], finished_at: str) -> None:
        self._connection.execute(
            """
            UPDATE albums SET
                status=?,
                tracks_expected=?,
                tracks_embedded=?,
                elapsed_s=?,
                error=?,
                finished_at=?
            WHERE spotify_album_id=?
            """,
            (
                result.get("status", "failed"),
                result.get("tracks_expected"),
                result.get("tracks_embedded"),
                result.get("elapsed_s"),
                result.get("error"),
                finished_at,
                result["spotify_album_id"],
            ),
        )
        self._connection.commit()

    def done_ids(self) -> set[str]:
        rows = self._connection.execute(
            "SELECT spotify_album_id FROM albums WHERE status IN ('done', 'partial')"
        ).fetchall()
        return {row[0] for row in rows}

    def get(self, spotify_album_id: str) -> dict[str, Any] | None:
        cursor = self._connection.execute(
            "SELECT * FROM albums WHERE spotify_album_id=?", (spotify_album_id,)
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [description[0] for description in cursor.description]
        return dict(zip(columns, row))

    def summary(self) -> list[dict[str, Any]]:
        cursor = self._connection.execute(
            """
            SELECT status, COUNT(*), COALESCE(SUM(tracks_embedded), 0),
                   COALESCE(SUM(tracks_expected), 0), COALESCE(SUM(elapsed_s), 0)
            FROM albums GROUP BY status
            """
        )
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def close(self) -> None:
        self._connection.close()
