"""Runtime configuration and paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv() -> None:
    try:
        from dotenv import load_dotenv as _load

        _load(REPO_ROOT / ".env")
    except ImportError:  # python-dotenv is optional at runtime
        pass


@dataclass
class Config:
    data_dir: Path = REPO_ROOT / "data"
    scratch_dir: Path | None = None
    models_dir: Path = REPO_ROOT / "tests" / "models"
    metadata_path: Path = REPO_ROOT / "tests" / "metadata.json"

    workers: int = 4
    download_workers: int = 4
    patch_hop: int = 128
    concurrent_fragments: int = 2
    retries: int = 3
    socket_timeout: int = 20
    min_tracks: int = 1

    force: bool = False
    keep_audio: bool = False
    refresh: bool = False
    limit: int | None = None

    cookies: Path | None = None
    ytmusic_auth: Path | None = None
    spotify_client_id: str | None = None
    spotify_client_secret: str | None = None

    # Derived paths ---------------------------------------------------------
    @property
    def work_dir(self) -> Path:
        return (self.scratch_dir or self.data_dir) / "work"

    @property
    def albums_dir(self) -> Path:
        return self.data_dir / "albums"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "catalog.jsonl"

    @property
    def state_path(self) -> Path:
        return self.data_dir / "state.db"

    @property
    def assembled_dir(self) -> Path:
        return self.data_dir / "assembled"

    def album_dir(self, spotify_album_id: str) -> Path:
        return self.albums_dir / _safe_id(spotify_album_id)

    def album_audio_dir(self, spotify_album_id: str) -> Path:
        return self.work_dir / _safe_id(spotify_album_id)

    @classmethod
    def from_namespace(cls, args: Any) -> "Config":
        load_dotenv()
        values: dict[str, Any] = {}
        for field in fields(cls):
            name = field.name
            if hasattr(args, name):
                value = getattr(args, name)
                if value is not None:
                    values[name] = value
        values.setdefault("spotify_client_id", os.getenv("SPOTIFY_CLIENT_ID"))
        values.setdefault("spotify_client_secret", os.getenv("SPOTIFY_CLIENT_SECRET"))
        auth = os.getenv("YTMUSIC_AUTH")
        if auth:
            values.setdefault("ytmusic_auth", Path(auth))
        cookies = os.getenv("YTDLP_COOKIES")
        if cookies:
            values.setdefault("cookies", Path(cookies))
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


def _safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)
