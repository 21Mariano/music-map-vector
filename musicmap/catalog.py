"""Catalog resolution: Spotify album -> YouTube Music album + tracklist."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .config import Config
from .matching import build_candidates, choose_album, match_tracks
from .spotify import SpotifyClient, filter_albums
from .util import (
    LOGGER_NAME,
    atomic_write_json,
    ensure_dir,
    iso_now,
    parse_year,
    read_json,
    read_jsonl,
    write_jsonl,
)
from .ytmusic import YTMusicClient

log = logging.getLogger(f"{LOGGER_NAME}.catalog")

MIN_COVERAGE = 0.5


def resolve_artist(
    cfg: Config,
    name: str,
    spotify: SpotifyClient,
    ytmusic: YTMusicClient,
) -> dict[str, Any]:
    spotify_artist = spotify.search_artist(name)
    if not spotify_artist:
        raise LookupError(f"Spotify could not find an artist named {name!r}")

    cache_path = _artist_cache_path(cfg, spotify_artist["id"])
    if not cfg.refresh:
        cached = read_json(cache_path)
        if isinstance(cached, dict):
            log.info("Using cached resolution for %s", cached.get("artist"))
            return cached

    log.info(
        "Resolving %s (Spotify id=%s, match %.2f)",
        spotify_artist.get("name"),
        spotify_artist["id"],
        spotify_artist.get("score", 0.0),
    )
    raw_albums = spotify.artist_albums(spotify_artist["id"])
    albums = filter_albums(raw_albums)
    albums = [album for album in albums if int(album.get("total_tracks") or 0) >= cfg.min_tracks]
    if cfg.limit:
        albums = albums[: cfg.limit]

    yt_artist = ytmusic.search_artist(spotify_artist.get("name") or name)
    yt_albums: list[dict[str, Any]] = []
    if yt_artist and yt_artist.get("channel_id"):
        try:
            page = ytmusic.artist(yt_artist["channel_id"])
            params = (page.get("albums") or {}).get("params")
            yt_albums = ytmusic.artist_albums(yt_artist["channel_id"], params)
        except Exception as error:  # noqa: BLE001 - catalog can still report unmatched
            log.warning("YouTube Music artist listing failed for %s: %s", name, error)

    resolved: list[dict[str, Any]] = []
    for spotify_album in albums:
        record = resolve_album(cfg, spotify_album, spotify_artist, yt_artist, yt_albums, spotify, ytmusic)
        resolved.append(record)

    payload = {
        "artist": spotify_artist.get("name") or name,
        "input_name": name,
        "spotify_artist_id": spotify_artist["id"],
        "spotify_match_score": round(float(spotify_artist.get("score") or 0.0), 4),
        "yt_artist_name": yt_artist.get("name") if yt_artist else None,
        "yt_channel_id": yt_artist.get("channel_id") if yt_artist else None,
        "yt_artist_match_score": round(float(yt_artist.get("score") or 0.0), 4) if yt_artist else 0.0,
        "spotify_albums_raw": len(raw_albums),
        "spotify_albums_filtered": len(albums),
        "yt_albums_listed": len(yt_albums),
        "resolved_at": iso_now(),
        "albums": resolved,
    }
    atomic_write_json(cache_path, payload)
    _log_artist_summary(payload)
    return payload


def resolve_album(
    cfg: Config,
    spotify_album: dict[str, Any],
    spotify_artist: dict[str, Any],
    yt_artist: dict[str, Any] | None,
    yt_albums: list[dict[str, Any]],
    spotify: SpotifyClient,
    ytmusic: YTMusicClient,
) -> dict[str, Any]:
    total_tracks = int(spotify_album.get("total_tracks") or 0)
    candidates = build_candidates(spotify_album, yt_albums, ytmusic.album)
    match = choose_album(spotify_album, candidates)

    tracks: list[dict[str, Any]] = []
    unmatched_tracks: list[dict[str, Any]] = []
    coverage = 0.0
    reason = match.reason
    quality = match.quality
    yt_details: dict[str, Any] | None = None
    yt_track_count: int | None = None

    if match.matched and match.yt:
        try:
            yt_details = ytmusic.album(match.yt["browse_id"])
        except Exception as error:  # noqa: BLE001
            log.warning("Could not fetch YouTube album %s: %s", match.yt["browse_id"], error)
            yt_details = None

    if yt_details:
        yt_track_count = int(yt_details.get("trackCount") or 0) or None
        playable = ytmusic.playable_tracks(yt_details)
        if quality == "exact":
            tracks = [_yt_track_record(index, track) for index, track in enumerate(playable, start=1)]
            coverage = len(tracks) / total_tracks if total_tracks else 0.0
        else:
            try:
                spotify_tracks = spotify.album_tracks(spotify_album["id"])
            except Exception as error:  # noqa: BLE001
                log.warning("Could not fetch Spotify tracklist for %s: %s", spotify_album.get("name"), error)
                spotify_tracks = []
            tracklist = match_tracks(spotify_tracks, playable)
            if tracklist.coverage >= MIN_COVERAGE:
                tracks = [match.to_dict() for match in tracklist.matches]
                unmatched_tracks = tracklist.unmatched
                coverage = tracklist.coverage
                reason = (
                    f"track-level match: {len(tracks)}/{len(spotify_tracks)} tracks "
                    f"({coverage:.0%} coverage)"
                )
            else:
                quality = "unmatched"
                reason = (
                    f"edition mismatch with {tracklist.coverage:.0%} track coverage "
                    f"({len(tracklist.matches)}/{len(spotify_tracks)})"
                )
                unmatched_tracks = tracklist.unmatched
                coverage = tracklist.coverage
                tracks = []

    if not match.matched:
        quality = "unmatched"
        reason = match.reason
    elif yt_details is None:
        quality = "unmatched"
        reason = "YouTube album detail request failed"

    record = {
        "spotify_album_id": spotify_album["id"],
        "spotify_artist_id": spotify_artist["id"],
        "artist": spotify_artist.get("name"),
        "album": spotify_album.get("name"),
        "release_date": spotify_album.get("release_date"),
        "year": parse_year(spotify_album.get("release_date")),
        "total_tracks": total_tracks,
        "album_type": spotify_album.get("album_type"),
        "yt_album_browse_id": match.yt["browse_id"] if match.matched and match.yt else None,
        "yt_album_title": match.yt["title"] if match.matched and match.yt else None,
        "yt_album_year": match.yt.get("year") if match.matched and match.yt else None,
        "yt_track_count": yt_track_count,
        "match_quality": quality,
        "match_reason": reason,
        "match_score": round(match.score, 4),
        "candidates": match.candidates,
        "coverage": round(coverage, 4),
        "downloadable_tracks": len(tracks),
        "tracks": tracks,
        "unmatched_tracks": unmatched_tracks,
        "resolved_at": iso_now(),
    }
    log.info(
        "  %-7s %-52s -> %-40s (%d/%d tracks)",
        quality,
        _short(record["album"]),
        _short(record["yt_album_title"] or "-"),
        len(tracks),
        total_tracks,
    )
    return record


def _yt_track_record(position: int, track: dict[str, Any]) -> dict[str, Any]:
    return {
        "position": position,
        "disc_number": 1,
        "track_number": track.get("track_number") or position,
        "spotify_track_id": None,
        "spotify_title": None,
        "spotify_duration_s": None,
        "title": track.get("title") or "",
        "duration_s": track.get("duration_s"),
        "video_id": track.get("video_id"),
        "score": 1.0,
    }


def _log_artist_summary(payload: dict[str, Any]) -> None:
    counts = {"exact": 0, "edition": 0, "unmatched": 0}
    for album in payload["albums"]:
        counts[album["match_quality"]] = counts.get(album["match_quality"], 0) + 1
    tracks = sum(album["downloadable_tracks"] for album in payload["albums"])
    log.info(
        "Resolved %s: %d albums (exact %d, edition %d, unmatched %d), %d downloadable tracks",
        payload["artist"],
        len(payload["albums"]),
        counts.get("exact", 0),
        counts.get("edition", 0),
        counts.get("unmatched", 0),
        tracks,
    )


def merge_catalog(cfg: Config, artist_payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = {row["spotify_album_id"]: row for row in read_jsonl(cfg.catalog_path)}
    for payload in artist_payloads:
        for album in payload["albums"]:
            existing[album["spotify_album_id"]] = album
    rows = sorted(
        existing.values(),
        key=lambda row: (
            (row.get("artist") or "").casefold(),
            row.get("release_date") or "",
            (row.get("album") or "").casefold(),
        ),
    )
    write_jsonl(cfg.catalog_path, rows)
    return rows


def load_catalog(cfg: Config) -> list[dict[str, Any]]:
    return read_jsonl(cfg.catalog_path)


def load_cached_artists(cfg: Config) -> list[dict[str, Any]]:
    directory = cfg.cache_dir / "catalog"
    if not directory.exists():
        return []
    payloads: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        payload = read_json(path)
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _artist_cache_path(cfg: Config, spotify_artist_id: str) -> Path:
    directory = ensure_dir(cfg.cache_dir / "catalog")
    return directory / f"{spotify_artist_id}.json"


def _short(value: str, width: int = 52) -> str:
    return value if len(value) <= width else value[: width - 1] + "…"
