"""Shared helpers: text normalization, similarity, atomic files, logging."""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LOGGER_NAME = "musicmap"

_EDITION_WORDS = {
    "album",
    "anniversary",
    "bonus",
    "clean",
    "collector",
    "complete",
    "deluxe",
    "edition",
    "explicit",
    "expanded",
    "extended",
    "instrumental",
    "legacy",
    "mix",
    "mono",
    "original",
    "remaster",
    "remastered",
    "reissue",
    "remix",
    "remixed",
    "remixes",
    "special",
    "stereo",
    "super",
    "version",
}

_PAREN_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FEAT_RE = re.compile(r"\b(?:feat|ft|featuring)\b.*$")
_DASH_SUFFIX_RE = re.compile(r"\s+-\s+.*$")


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_title(text: str) -> str:
    """Base album title: no accents, no parentheses, no years, no edition words."""
    value = strip_accents(text).casefold().replace("&", " and ")
    value = _PAREN_RE.sub(" ", value)
    value = _YEAR_RE.sub(" ", value)
    value = _NON_ALNUM_RE.sub(" ", value)
    tokens = [token for token in value.split() if token not in _EDITION_WORDS]
    return " ".join(tokens)


def normalize_artist(text: str) -> str:
    value = strip_accents(text).casefold().replace("&", " and ")
    value = _NON_ALNUM_RE.sub(" ", value)
    return " ".join(value.split())


def normalize_track_title(text: str) -> str:
    """Track title: drops feat credits, remaster suffixes and edition markers."""
    value = strip_accents(text).casefold().replace("&", " and ")
    value = _PAREN_RE.sub(" ", value)
    value = _DASH_SUFFIX_RE.sub(" ", value)
    value = _FEAT_RE.sub(" ", value)
    value = _NON_ALNUM_RE.sub(" ", value)
    tokens = [token for token in value.split() if token not in _EDITION_WORDS]
    return " ".join(tokens)


def similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def token_contains(shorter: str, longer: str) -> bool:
    left = set(shorter.split())
    right = set(longer.split())
    return bool(left) and left <= right


def title_match_score(left: str, right: str) -> float:
    """Similarity of two raw album titles after base-title normalization."""
    left_norm, right_norm = normalize_title(left), normalize_title(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    score = similarity(left_norm, right_norm)
    if token_contains(left_norm, right_norm) or token_contains(right_norm, left_norm):
        score = max(score, 0.90)
    return score


def track_match_score(left: str, right: str) -> float:
    left_norm, right_norm = normalize_track_title(left), normalize_track_title(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    score = similarity(left_norm, right_norm)
    if token_contains(left_norm, right_norm) or token_contains(right_norm, left_norm):
        score = max(score, 0.90)
    return score


def parse_year(value: Any) -> int | None:
    if value is None:
        return None
    match = re.search(r"(19|20)\d{2}", str(value))
    return int(match.group(0)) if match else None


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    handle, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError:
        logging.getLogger(LOGGER_NAME).warning("Ignoring corrupt JSON at %s", path)
        return default


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    handle, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except FileNotFoundError:
        return []
    return rows


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def human_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"
