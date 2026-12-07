"""Track downloads through yt-dlp: raw container, id-based filenames, retries."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import Config
from .util import LOGGER_NAME, ensure_dir

log = logging.getLogger(f"{LOGGER_NAME}.download")

_INCOMPLETE_SUFFIXES = {".part", ".ytdl", ".temp", ".tmp"}


class DownloadError(RuntimeError):
    pass


def find_audio(directory: Path, video_id: str) -> Path | None:
    """Locate a fully written audio file for ``video_id`` (never a .part)."""
    if not directory.exists():
        return None
    candidates = [
        path
        for path in directory.glob(f"{video_id}.*")
        if path.is_file() and path.suffix.lower() not in _INCOMPLETE_SUFFIXES
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_size)


def _options(cfg: Config, directory: Path) -> dict[str, Any]:
    options: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": str(directory / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": cfg.retries,
        "fragment_retries": cfg.retries,
        "socket_timeout": cfg.socket_timeout,
        "concurrent_fragment_downloads": max(1, cfg.concurrent_fragments),
        "continuedl": True,
        "overwrites": False,
        "restrictfilenames": False,
    }
    if cfg.cookies and Path(cfg.cookies).exists():
        options["cookiefile"] = str(cfg.cookies)
    return options


def download_track(cfg: Config, video_id: str, directory: Path) -> Path:
    """Download one track and return its path. Reuses an existing file."""
    existing = find_audio(directory, video_id)
    if existing and not cfg.force:
        return existing

    try:
        import yt_dlp
    except ImportError as error:  # pragma: no cover - dependency is pinned
        raise DownloadError("yt-dlp is not installed") from error

    ensure_dir(directory)
    url = f"https://www.youtube.com/watch?v={quote(video_id)}"
    last_error: Exception | None = None
    attempts = max(1, cfg.retries)
    
    for attempt in range(attempts):
        try:
            with yt_dlp.YoutubeDL(_options(cfg, directory)) as ydl:
                ydl.extract_info(url, download=True)
            path = find_audio(directory, video_id)
            if path:
                return path
            raise DownloadError("yt-dlp finished but produced no audio file")
        except Exception as error:  # noqa: BLE001 - yt-dlp raises many types
            last_error = error
            if attempt + 1 == attempts:
                break
            delay = min(30.0, 2.0 * (attempt + 1))
            log.warning("Download %s failed (%s); retry in %.0fs", video_id, error, delay)
            time.sleep(delay)
    raise DownloadError(f"Could not download {video_id}: {last_error}") from last_error


def cleanup_audio(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)
