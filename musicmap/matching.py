"""Album and track matching between Spotify metadata and YouTube Music."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .util import parse_year, title_match_score, track_match_score

AlbumFetcher = Callable[[str], dict[str, Any]]


@dataclass
class AlbumCandidate:
    browse_id: str
    title: str
    year: int | None
    title_score: float
    track_count: int | None = None
    track_delta: int | None = None
    year_delta: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "browse_id": self.browse_id,
            "title": self.title,
            "year": self.year,
            "title_score": round(self.title_score, 4),
            "track_count": self.track_count,
            "track_delta": self.track_delta,
            "year_delta": self.year_delta,
        }


@dataclass
class AlbumMatch:
    yt: dict[str, Any] | None
    quality: str
    reason: str
    score: float
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def matched(self) -> bool:
        return self.yt is not None


@dataclass
class TrackMatch:
    position: int
    disc_number: int
    track_number: int
    spotify_track_id: str | None
    spotify_title: str
    spotify_duration_s: int | None
    yt: dict[str, Any]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "disc_number": self.disc_number,
            "track_number": self.track_number,
            "spotify_track_id": self.spotify_track_id,
            "spotify_title": self.spotify_title,
            "spotify_duration_s": self.spotify_duration_s,
            "title": self.yt.get("title") or "",
            "duration_s": self.yt.get("duration_s"),
            "video_id": self.yt.get("video_id"),
            "score": round(self.score, 4),
        }


@dataclass
class TracklistMatch:
    matches: list[TrackMatch]
    unmatched: list[dict[str, Any]]
    coverage: float


def build_candidates(
    spotify_album: dict[str, Any],
    yt_albums: list[dict[str, Any]],
    fetch_album: AlbumFetcher,
    max_candidates: int = 6,
) -> list[AlbumCandidate]:
    """Rank YouTube albums by base title, then verify the leading candidates.

    Only the leading candidates pay the ``get_album`` request; the rest keep
    their title/year score without a track count.
    """
    spotify_year = parse_year(spotify_album.get("release_date"))
    total_tracks = int(spotify_album.get("total_tracks") or 0)

    scored: list[AlbumCandidate] = []
    for album in yt_albums:
        browse_id = album.get("browseId")
        if not browse_id:
            continue
        title = album.get("title") or ""
        score = title_match_score(spotify_album.get("name", ""), title)
        if score < 0.55:
            continue
        year = parse_year(album.get("year"))
        scored.append(
            AlbumCandidate(
                browse_id=browse_id,
                title=title,
                year=year,
                title_score=score,
                year_delta=abs(year - spotify_year) if year and spotify_year else None,
            )
        )

    scored.sort(
        key=lambda candidate: (
            -candidate.title_score,
            candidate.year_delta if candidate.year_delta is not None else 99,
        )
    )

    for candidate in scored[:max_candidates]:
        try:
            details = fetch_album(candidate.browse_id)
        except Exception:  # noqa: BLE001 - a failed lookup must not fail the album
            continue
        track_count = details.get("trackCount")
        candidate.track_count = int(track_count) if track_count is not None else None
        if candidate.track_count is not None and total_tracks:
            candidate.track_delta = abs(candidate.track_count - total_tracks)

    return scored


def choose_album(spotify_album: dict[str, Any], candidates: list[AlbumCandidate]) -> AlbumMatch:
    total_tracks = int(spotify_album.get("total_tracks") or 0)
    evidence = [candidate.to_dict() for candidate in candidates]

    exact = [
        candidate
        for candidate in candidates
        if candidate.title_score >= 0.90
        and candidate.track_delta is not None
        and candidate.track_delta <= 1
    ]
    if exact:
        exact.sort(
            key=lambda candidate: (
                candidate.track_delta if candidate.track_delta is not None else 99,
                candidate.year_delta if candidate.year_delta is not None else 99,
                -candidate.title_score,
            )
        )
        best = exact[0]
        return AlbumMatch(
            yt=_slim(best),
            quality="exact",
            reason=f"title+track count match ({best.track_count} tracks)",
            score=best.title_score,
            candidates=evidence,
        )

    editions = [candidate for candidate in candidates if candidate.title_score >= 0.75]
    if editions:
        editions.sort(
            key=lambda candidate: (
                candidate.track_delta if candidate.track_delta is not None else 999,
                candidate.year_delta if candidate.year_delta is not None else 99,
                -candidate.title_score,
            )
        )
        best = editions[0]
        return AlbumMatch(
            yt=_slim(best),
            quality="edition",
            reason=(
                f"closest edition ({best.track_count or '?'} tracks vs "
                f"{total_tracks} expected)"
            ),
            score=best.title_score,
            candidates=evidence,
        )

    return AlbumMatch(
        yt=None,
        quality="unmatched",
        reason="no YouTube album above the title threshold",
        score=0.0,
        candidates=evidence,
    )


def _slim(candidate: AlbumCandidate) -> dict[str, Any]:
    return {
        "browse_id": candidate.browse_id,
        "title": candidate.title,
        "year": candidate.year,
        "track_count": candidate.track_count,
        "title_score": round(candidate.title_score, 4),
    }


def match_tracks(
    spotify_tracks: list[dict[str, Any]],
    yt_tracks: list[dict[str, Any]],
    min_title_score: float = 0.70,
) -> TracklistMatch:
    """Greedy one-to-one track matching by normalized title and duration."""
    pairs: list[tuple[float, int, int]] = []
    for spotify_index, spotify_track in enumerate(spotify_tracks):
        for yt_index, yt_track in enumerate(yt_tracks):
            title_score = track_match_score(
                spotify_track.get("title", ""), yt_track.get("title", "")
            )
            if title_score < min_title_score:
                continue
            duration_delta = _duration_delta(
                spotify_track.get("duration_s"), yt_track.get("duration_s")
            )
            combined = title_score
            if duration_delta is not None:
                tolerance = max(6.0, 0.04 * min(
                    spotify_track.get("duration_s") or 0,
                    yt_track.get("duration_s") or 0,
                ))
                combined += 0.10 if duration_delta <= tolerance else -0.25
            pairs.append((combined, spotify_index, yt_index))

    pairs.sort(key=lambda entry: entry[0], reverse=True)
    used_spotify: set[int] = set()
    used_yt: set[int] = set()
    chosen: list[tuple[int, int, float]] = []
    for score, spotify_index, yt_index in pairs:
        if spotify_index in used_spotify or yt_index in used_yt:
            continue
        used_spotify.add(spotify_index)
        used_yt.add(yt_index)
        chosen.append((spotify_index, yt_index, score))

    chosen.sort(key=lambda entry: entry[0])
    matches: list[TrackMatch] = []
    for position, (spotify_index, yt_index, score) in enumerate(chosen, start=1):
        spotify_track = spotify_tracks[spotify_index]
        matches.append(
            TrackMatch(
                position=position,
                disc_number=int(spotify_track.get("disc_number") or 1),
                track_number=int(spotify_track.get("track_number") or position),
                spotify_track_id=spotify_track.get("spotify_track_id"),
                spotify_title=spotify_track.get("title") or "",
                spotify_duration_s=spotify_track.get("duration_s"),
                yt=yt_tracks[yt_index],
                score=score,
            )
        )

    unmatched = [
        {
            "position": index + 1,
            "title": track.get("title"),
            "duration_s": track.get("duration_s"),
            "disc_number": track.get("disc_number"),
            "track_number": track.get("track_number"),
        }
        for index, track in enumerate(spotify_tracks)
        if index not in used_spotify
    ]

    total = len(spotify_tracks)
    coverage = len(matches) / total if total else 0.0
    return TracklistMatch(matches=matches, unmatched=unmatched, coverage=coverage)


def _duration_delta(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    try:
        return abs(float(left) - float(right))
    except (TypeError, ValueError):
        return None
