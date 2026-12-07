"""Command line entry point: resolve, run, assemble, report, bench, doctor."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import Config
from .util import human_seconds, setup_logging

log = logging.getLogger("musicmap.cli")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=None, help="Artifact root (default: <repo>/data)")
    common.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Root for downloaded audio (default: data dir); use a fast local disk",
    )
    common.add_argument("--models-dir", type=Path, default=None, help="Directory with the .pb models")
    common.add_argument("--metadata-dir", dest="metadata_path", type=Path, default=None, help="metadata.json path")
    common.add_argument("--cookies", type=Path, default=None, help="Netscape cookies file for yt-dlp")
    common.add_argument("--ytmusic-auth", type=Path, default=None, help="ytmusicapi oauth.json")
    common.add_argument("--refresh", action="store_true", help="Ignore cached catalog/API responses")
    common.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")

    parser = argparse.ArgumentParser(
        prog="python -m musicmap",
        description="Spotify catalog + YouTube Music audio + Essentia embeddings",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve = subparsers.add_parser(
        "resolve", parents=[common], help="Resolve Spotify artists/albums to YouTube Music"
    )
    resolve.add_argument("artists", nargs="+", help="Artist names, e.g. 'The Beatles'")
    resolve.add_argument("--limit", type=int, default=None, help="Max albums per artist")
    resolve.add_argument("--min-album-tracks", type=int, default=None, help="Skip albums shorter than N tracks")

    run = subparsers.add_parser(
        "run", parents=[common], help="Download + embed every unresolved album in the catalog"
    )
    run.add_argument("--artist", action="append", default=None, help="Only albums whose artist contains this")
    run.add_argument("--album-id", action="append", default=None, help="Only this Spotify album id (repeatable)")
    run.add_argument("--limit", type=int, default=None, help="Process at most N albums")
    run.add_argument("--workers", type=int, default=None, help="Album processes (default 4)")
    run.add_argument("--download-workers", type=int, default=None, help="yt-dlp threads per album (default 4)")
    run.add_argument("--keep-audio", action="store_true", help="Do not delete audio after a finished album")
    run.add_argument("--force", action="store_true", help="Redo albums even if artifacts exist")

    subparsers.add_parser("assemble", parents=[common], help="Build flat matrices under data/assembled")
    report = subparsers.add_parser("report", parents=[common], help="Show progress from state.db")
    report.add_argument("--json", action="store_true", help="Machine-readable output")

    bench = subparsers.add_parser("bench", parents=[common], help="Measure decode + embedding for one track")
    bench.add_argument("--file", type=Path, default=None, help="Existing audio file")
    bench.add_argument("--video-id", default=None, help="Download this YouTube video first")
    bench.add_argument("--runs", type=int, default=2, help="Measured repetitions (default 2)")

    # check ffmpeg, models, credentials and paths
    subparsers.add_parser("doctor", parents=[common], help="Check ffmpeg, models, credentials and paths")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    cfg = Config.from_namespace(args)
    
    limit = getattr(args, "limit", None)
    if limit is not None:
        cfg.limit = limit

    min_tracks = getattr(args, "min_album_tracks", None)
    if min_tracks is not None:
        cfg.min_tracks = min_tracks

    handlers = {
        "resolve": _resolve,
        "run": _run,
        "assemble": _assemble,
        "report": _report,
        "bench": _bench,
        "doctor": _doctor,
    }

    return handlers[args.command](cfg, args)


def _resolve(cfg: Config, args: argparse.Namespace) -> int:
    from .catalog import merge_catalog, resolve_artist
    from .spotify import SpotifyClient
    from .ytmusic import YTMusicClient

    spotify = SpotifyClient(cfg)
    ytmusic = YTMusicClient(cfg)
    payloads: list[dict[str, Any]] = []
    try:
        for name in args.artists:
            payloads.append(resolve_artist(cfg, name, spotify, ytmusic))
    finally:
        spotify.close()
        ytmusic.close()

    rows = merge_catalog(cfg, payloads)
    unresolved: list[str] = []
    for payload in payloads:
        for album in payload["albums"]:
            if album["match_quality"] == "unmatched":
                unresolved.append(f"{album['artist']} — {album['album']}: {album['match_reason']}")
    print(
        f"Catalog: {len(rows)} albums from {len(payloads)} artist(s); "
        f"{sum(1 for album in rows if album['match_quality'] != 'unmatched')} resolved, "
        f"{sum(1 for album in rows if album['match_quality'] == 'unmatched')} unmatched"
    )
    for line in unresolved[:20]:
        print(f"  unmatched: {line}")
    if len(unresolved) > 20:
        print(f"  … {len(unresolved) - 20} more unmatched")
    return 0


def _run(cfg: Config, args: argparse.Namespace) -> int:
    from .catalog import load_catalog
    from .runner import run_albums, select_albums

    catalog = load_catalog(cfg)
    if not catalog:
        print(f"No catalog at {cfg.catalog_path}; run `resolve` first", file=sys.stderr)
        return 1
    albums = select_albums(cfg, catalog, args.artist, args.album_id, args.limit)
    if not albums:
        print("No albums selected", file=sys.stderr)
        return 1
    print(
        f"Running {len(albums)} albums with {args.workers or cfg.workers} workers; "
        f"audio under {cfg.work_dir}"
    )
    summary = run_albums(
        cfg,
        albums,
        workers=args.workers,
        progress=print,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 2


def _assemble(cfg: Config, args: argparse.Namespace) -> int:
    from .assemble import assemble

    manifest = assemble(cfg)
    print(json.dumps(manifest, indent=2))
    return 0


def _report(cfg: Config, args: argparse.Namespace) -> int:
    from .catalog import load_catalog
    from .store import StateDB, album_paths
    from .util import read_json

    catalog = load_catalog(cfg)
    states: dict[str, dict[str, Any]] = {}
    if cfg.state_path.exists():
        db = StateDB(cfg.state_path)
        try:
            for row in catalog:
                state = db.get(row["spotify_album_id"])
                if state:
                    states[row["spotify_album_id"]] = state
        finally:
            db.close()

    complete = sum(
        1 for row in catalog if album_paths(cfg, row["spotify_album_id"]).complete()
    )
    quality: dict[str, int] = {}
    for row in catalog:
        quality[row["match_quality"]] = quality.get(row["match_quality"], 0) + 1

    assemble_manifest = read_json(cfg.assembled_dir / "manifest.json", default={})
    payload = {
        "catalog_albums": len(catalog),
        "catalog_by_match_quality": quality,
        "complete_albums": complete,
        "state": states,
        "assembled": assemble_manifest,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print(f"Catalog: {len(catalog)} albums ({_quality_line(quality)})")
    print(f"Artifacts: {complete} complete album(s) under {cfg.albums_dir}")
    for row in catalog:
        state = states.get(row["spotify_album_id"])
        marker = "✓" if album_paths(cfg, row["spotify_album_id"]).complete() else " "
        status = state["status"] if state else "pending"
        tracks = (
            f"{state['tracks_embedded']}/{state['tracks_expected']}"
            if state and state.get("tracks_embedded") is not None
            else "-"
        )
        elapsed = human_seconds(state["elapsed_s"]) if state and state.get("elapsed_s") else "-"
        print(
            f" {marker} {status:<9} {tracks:>7} {elapsed:>6}  "
            f"{(row.get('artist') or '?')[:28]:<28} {(row.get('album') or '?')[:44]}"
        )
    if assemble_manifest:
        print(
            f"Assembled: {assemble_manifest.get('albums')} albums, "
            f"{assemble_manifest.get('tracks')} tracks at {cfg.assembled_dir}"
        )
    return 0


def _bench(cfg: Config, args: argparse.Namespace) -> int:
    from .diagnostics import bench_track
    from .download import download_track

    path: Path | None = args.file
    if path is None:
        if not args.video_id:
            print("Provide --file or --video-id", file=sys.stderr)
            return 1
        directory = cfg.work_dir / "bench"
        print(f"Downloading {args.video_id}…")
        path = download_track(cfg, args.video_id, directory)
    try:
        result = bench_track(cfg, path, runs=args.runs)
    except Exception as error:  # noqa: BLE001
        print(f"Bench failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def _doctor(cfg: Config, args: argparse.Namespace) -> int:
    from .diagnostics import STATUS_FAIL, STATUS_WARN, diagnose
    symbols = {"ok": "✓", "warn": "!", "fail": "✗"}

    checks = diagnose(cfg)
    for check in checks:
        print(f" {symbols.get(check['status'], '?')} {check['name']:<20} {check['detail']}")

    failures = sum(1 for check in checks if check["status"] == STATUS_FAIL)
    warnings = sum(1 for check in checks if check["status"] == STATUS_WARN)
    oks = len(checks) - failures - warnings

    print(f"{len(checks)} checks: {oks} ok, {warnings} warnings, {failures} failures")

    return 1 if failures else 0


def _quality_line(quality: dict[str, int]) -> str:
    return ", ".join(f"{key} {value}" for key, value in sorted(quality.items())) or "empty"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
