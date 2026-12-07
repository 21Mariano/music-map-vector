"""Spotify catalog access (artist search, albums, tracklists)."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Iterable

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from .config import Config
from .util import LOGGER_NAME, normalize_artist, parse_year, similarity

log = logging.getLogger(f"{LOGGER_NAME}.spotify")

_REMASTER_RE = re.compile(
    r"\(\s*(?:(\d{4})\s+)?remaster(?:ed)?(?:\s+(\d{4}))?\s*\)",
    re.IGNORECASE,
)
_EDITION_RE = re.compile(r"\b(?:super\s+)?deluxe\b|\bmix\b|\bremix(?:ed)?\b", re.IGNORECASE)


class SpotifyError(RuntimeError):
    pass


class SpotifyClient:
    def __init__(self, cfg: Config):
        if not cfg.spotify_client_id or not cfg.spotify_client_secret:
            raise SpotifyError(
                "Missing Spotify credentials. Set SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET (or create a .env file)."
            )
        credentials = SpotifyClientCredentials(
            client_id=cfg.spotify_client_id,
            client_secret=cfg.spotify_client_secret,
        )
        self.cfg = cfg
        self._client = spotipy.Spotify(
            client_credentials_manager=credentials,
            requests_timeout=20,
            retries=5,
            status_retries=5,
            backoff_factor=0.5,
        )

    # -- artist ------------------------------------------------------------
    def search_artist(self, name: str) -> dict[str, Any] | None:
        try:
            response = self._client.search(q=f'artist:"{name}"', type="artist", limit=10)
        except spotipy.SpotifyException as error:
            raise SpotifyError(f"Spotify artist search failed for {name!r}: {error}") from error
        
        items = (response.get("artists") or {}).get("items") or []
        if not items:
            return None
        
        target = normalize_artist(name)
        ranked: list[tuple[float, int, dict[str, Any]]] = []

        for item in items:
            score = similarity(target, normalize_artist(item.get("name", "")))
            ranked.append((score, int(item.get("popularity") or 0), item))

        ranked.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        score, _, best = ranked[0]

        if score < 0.55:
            log.warning("Spotify returned no close artist match for %r (best %.2f)", name, score)
            
        return {
            "id": best["id"],
            "name": best.get("name"),
            "score": score,
            "popularity": best.get("popularity"),
            "genres": best.get("genres") or [],
        }

    # -- albums ------------------------------------------------------------
    def artist_albums(self, artist_id: str) -> list[dict[str, Any]]:
        """All albums for an artist. Spotify caps this endpoint at limit=10."""
        try:
            page = self._client.artist_albums(
                artist_id, include_groups="album", limit=10
            )
            items: list[dict[str, Any]] = list(page.get("items") or [])
            while page.get("next"):
                page = self._client.next(page)
                items.extend(page.get("items") or [])
        except spotipy.SpotifyException as error:
            raise SpotifyError(f"Spotify album listing failed: {error}") from error

        deduped: dict[str, dict[str, Any]] = {}
        for item in items:
            deduped.setdefault(item["id"], item)
        return list(deduped.values())

    def album_tracks(self, album_id: str) -> list[dict[str, Any]]:
        try:
            page = self._client.album_tracks(album_id, limit=50)
            items: list[dict[str, Any]] = list(page.get("items") or [])
            while page.get("next"):
                page = self._client.next(page)
                items.extend(page.get("items") or [])
        except spotipy.SpotifyException as error:
            raise SpotifyError(f"Spotify tracklist failed for {album_id}: {error}") from error
        tracks: list[dict[str, Any]] = []
        for item in items:
            tracks.append(
                {
                    "spotify_track_id": item.get("id"),
                    "title": item.get("name") or "",
                    "duration_s": round((item.get("duration_ms") or 0) / 1000),
                    "disc_number": item.get("disc_number") or 1,
                    "track_number": item.get("track_number") or 0,
                }
            )
        return tracks

    def close(self) -> None:
        session = getattr(self._client, "_session", None)
        if session is not None:
            session.close()


def filter_albums(albums: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse Spotify editions to one album per base title.

    Keeps the newest remaster when remasters exist, otherwise the plain title,
    otherwise a non-deluxe/non-mix variant. This is the notebook rule, kept
    verbatim so the catalog does not silently change.
    """
    albums_by_title: dict[str, list[tuple[dict[str, Any], str, str]]] = defaultdict(list)
    for album in albums:
        name = album.get("name", "")
        parts = name.split("(", 1)
        base = parts[0].strip()
        suffix = f"({parts[1]}" if len(parts) > 1 else ""
        albums_by_title[base.casefold()].append((album, base, suffix))

    filtered: list[dict[str, Any]] = []
    for versions in albums_by_title.values():
        remasters: list[tuple[int, dict[str, Any]]] = []
        for album, _base, suffix in versions:
            match = _REMASTER_RE.search(suffix)
            if match:
                year = match.group(1) or match.group(2)
                remasters.append((int(year) if year else 0, album))

        if remasters:
            filtered.append(max(remasters, key=lambda entry: entry[0])[1])
            continue

        original = [album for album, _base, suffix in versions if not suffix]
        if original:
            filtered.append(original[0])
            continue

        other_versions = [
            album for album, _base, suffix in versions if not _EDITION_RE.search(suffix)
        ]
        if other_versions:
            filtered.append(other_versions[0])

    return sorted(filtered, key=lambda album: (album.get("release_date") or "", album.get("name") or ""))


def album_year(album: dict[str, Any]) -> int | None:
    return parse_year(album.get("release_date"))
