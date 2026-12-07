"""YouTube Music access.

The installed ytmusicapi (1.12.4) has a parser bug in ``get_artist_albums``: the
artist page now returns the "Top songs" shelf as the first section, so the
library navigates to the wrong node and raises ``KeyError``. This client reads
the artist discography page (``MPAD<channelId>``) directly instead.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from ytmusicapi import YTMusic
from ytmusicapi.continuations import get_continuations
from ytmusicapi.parsers.library import parse_albums

from .config import Config
from .util import LOGGER_NAME, normalize_artist, read_json, similarity, atomic_write_json, ensure_dir

log = logging.getLogger(f"{LOGGER_NAME}.ytmusic")


class YTMusicError(RuntimeError):
    pass


def _retry(action: Callable[[], Any], attempts: int = 3, base_delay: float = 1.0) -> Any:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - API raises many types
            last_error = error
            if attempt + 1 == attempts:
                break
            delay = base_delay * (2**attempt)
            log.warning("YouTube Music call failed (%s); retrying in %.0fs", error, delay)
            time.sleep(delay)
    raise YTMusicError(str(last_error)) from last_error


class YTMusicClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        auth = str(cfg.ytmusic_auth) if cfg.ytmusic_auth and cfg.ytmusic_auth.exists() else None
        self._client = YTMusic(auth=auth)
        self._cache_dir = ensure_dir(cfg.cache_dir / "yt")
        self._artist_cache = ensure_dir(self._cache_dir / "artists")
        self._album_cache = ensure_dir(self._cache_dir / "albums")

    # -- artist ------------------------------------------------------------
    def artist(self, channel_id: str) -> dict[str, Any]:
        """Slim artist page: name, channel id and the discography params."""
        cache_path = self._artist_cache / f"{channel_id}.artist.json"
        if not self.cfg.refresh:
            cached = read_json(cache_path)
            if isinstance(cached, dict):
                return cached
        raw = _retry(lambda: self._client.get_artist(channel_id))
        slim = {
            "channel_id": raw.get("channelId") or channel_id,
            "name": raw.get("name"),
            "albums": {
                "browse_id": (raw.get("albums") or {}).get("browseId"),
                "params": (raw.get("albums") or {}).get("params"),
            },
            "subscribers": raw.get("subscribers"),
        }
        atomic_write_json(cache_path, slim)
        return slim

    def search_artist(self, name: str) -> dict[str, Any] | None:
        results = _retry(lambda: self._client.search(name, filter="artists", limit=8))
        if not results:
            return None
        target = normalize_artist(name)
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in results:
            artist_name = item.get("artist") or item.get("name") or ""
            score = similarity(target, normalize_artist(artist_name))
            if score >= 0.6:
                scored.append((score, item))
        if not scored:
            return None
        scored.sort(key=lambda pair: pair[0], reverse=True)
        score, best = scored[0]
        return {
            "name": best.get("artist") or best.get("name"),
            "channel_id": best.get("browseId"),
            "score": score,
        }

    def artist_albums(self, channel_id: str, params: str | None) -> list[dict[str, Any]]:
        cache_path = self._artist_cache / f"{channel_id}.json"
        if not self.cfg.refresh:
            cached = read_json(cache_path)
            if isinstance(cached, list):
                return cached

        albums = self._fetch_discography(channel_id, params)
        atomic_write_json(cache_path, albums)
        return albums

    def _fetch_discography(self, channel_id: str, params: str | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"browseId": f"MPAD{channel_id}"}
        if params:
            body["params"] = params
        response = _retry(lambda: self._client._send_request("browse", body))
        try:
            container = self._find_discography_container(response)
        except LookupError:
            container = None

        if container is not None:
            items = container.get("items") or []
            albums = parse_albums(items)

            def request_func(additional: dict[str, str]) -> dict[str, Any]:
                return self._client._send_request("browse", body, additional)

            albums.extend(
                get_continuations(
                    container,
                    "gridContinuation",
                    None,
                    request_func,
                    lambda contents: parse_albums(contents),
                )
            )
            if albums:
                return albums

        # Last resort: the library call. It is broken on some layouts, so only
        # reach it when the explicit page parse found nothing.
        if not params:
            return []
        try:
            return _retry(lambda: self._client.get_artist_albums(channel_id, params))
        except Exception as error:  # noqa: BLE001
            raise YTMusicError(
                "Could not enumerate artist albums through the discography page "
                f"or get_artist_albums: {error}"
            ) from error

    @staticmethod
    def _find_discography_container(response: dict[str, Any]) -> dict[str, Any]:
        sections = (
            response["contents"]["singleColumnBrowseResultsRenderer"]["tabs"][0]["tabRenderer"]["content"]
            ["sectionListRenderer"]["contents"]
        )
        for section in sections:
            if "gridRenderer" in section:
                return section["gridRenderer"]
        for section in sections:
            carousel = section.get("musicCarouselShelfRenderer")
            if not carousel:
                continue
            header = carousel.get("header", {}).get("musicCarouselShelfBasicHeaderRenderer", {})
            title = "".join(part.get("text", "") for part in header.get("title", {}).get("runs", []))
            if title.casefold() == "albums":
                return {"items": carousel.get("contents", []), "continuations": carousel.get("continuations")}
        raise LookupError("No album grid or carousel found")

    # -- albums ------------------------------------------------------------
    def album(self, browse_id: str) -> dict[str, Any]:
        cache_path = self._album_cache / f"{browse_id}.json"
        if not self.cfg.refresh:
            cached = read_json(cache_path)
            if isinstance(cached, dict):
                return cached
        details = _retry(lambda: self._client.get_album(browse_id))
        atomic_write_json(cache_path, details)
        return details

    @staticmethod
    def playable_tracks(album: dict[str, Any]) -> list[dict[str, Any]]:
        tracks: list[dict[str, Any]] = []
        for track in album.get("tracks") or []:
            video_id = track.get("videoId")
            if not video_id or track.get("isAvailable") is False:
                continue
            tracks.append(
                {
                    "video_id": video_id,
                    "title": track.get("title") or "",
                    "duration_s": track.get("duration_seconds"),
                    "track_number": track.get("trackNumber"),
                }
            )
        return tracks

    def close(self) -> None:
        session = getattr(self._client, "_session", None)
        if session is not None:
            session.close()


def artist_album_params(artist: dict[str, Any]) -> str | None:
    albums = artist.get("albums") or {}
    return albums.get("params")


def artist_channel(artist: dict[str, Any]) -> str | None:
    return artist.get("channelId")
