"""Parent-side orchestration: process pool, state DB, progress and ETA."""

from __future__ import annotations

import logging
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Any, Callable, Iterable

from .config import Config
from .store import StateDB, album_paths
from .util import LOGGER_NAME, human_seconds, iso_now
from .worker import STATUS_DONE, STATUS_PARTIAL, STATUS_SKIPPED, process_album

log = logging.getLogger(f"{LOGGER_NAME}.runner")


def select_albums(
    cfg: Config,
    catalog: Iterable[dict[str, Any]],
    artists: list[str] | None = None,
    album_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    
    wanted_artists = {name.casefold() for name in artists or []}
    wanted_ids = set(album_ids or [])

    selected: list[dict[str, Any]] = []

    for album in catalog:
        if wanted_ids and album.get("spotify_album_id") not in wanted_ids:
            continue

        if wanted_artists:
            artist = (album.get("artist") or "").casefold()
            if not any(name in artist for name in wanted_artists):
                continue

        selected.append(album)
        
        if limit and len(selected) >= limit:
            break

    return selected


def run_albums(
    cfg: Config,
    albums: list[dict[str, Any]],
    workers: int | None = None,
    db: StateDB | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    workers = max(1, int(workers or cfg.workers))
    emit = progress or (lambda line: log.info("%s", line))
    owns_db = db is None
    db = db or StateDB(cfg.state_path)

    pending: list[dict[str, Any]] = []
    skipped = 0
    for album in albums:
        paths = album_paths(cfg, album["spotify_album_id"])
        if paths.is_done() and not cfg.force:
            skipped += 1
            continue
        if not album.get("tracks"):
            skipped += 1
            continue
        pending.append(album)

    if skipped:
        emit(f"Skipping {skipped} already processed or empty albums")

    started = time.perf_counter()
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_embedded = 0
    durations: list[float] = []

    if not pending:
        if owns_db:
            db.close()
        return {
            "albums": 0,
            "skipped": skipped,
            "done": 0,
            "partial": 0,
            "failed": 0,
            "embedded": 0,
            "elapsed_s": round(time.perf_counter() - started, 2),
        }

    context = multiprocessing.get_context("spawn")
    total = len(pending)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        queue = pending[:]
        in_flight: dict[Future, dict[str, Any]] = {}

        def submit_next() -> None:
            while queue and len(in_flight) < workers * 2:
                album = queue.pop(0)
                db.start(album, iso_now())
                in_flight[pool.submit(process_album, cfg, album)] = album

        submit_next()
        finished = 0
        while in_flight:
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for future in done:
                album = in_flight.pop(future)
                try:
                    result = future.result()
                except Exception as error:  # noqa: BLE001 - a crashed worker must not stop the run
                    log.error("Worker crashed on %s: %s", album.get("album"), error)
                    result = {
                        "spotify_album_id": album["spotify_album_id"],
                        "status": "failed",
                        "tracks_expected": len(album.get("tracks") or []),
                        "tracks_embedded": 0,
                        "elapsed_s": 0.0,
                        "error": f"worker crashed: {error}",
                    }
                db.finish(result, iso_now())
                finished += 1
                if result["status"] == STATUS_SKIPPED:
                    skipped += 1
                else:
                    completed.append(result)
                    total_embedded += int(result.get("tracks_embedded") or 0)
                    durations.append(float(result.get("elapsed_s") or 0.0))
                    if result["status"] == "failed":
                        failures.append(result)
                emit(_format_progress(finished, total, result, durations, workers))
            submit_next()

    elapsed = time.perf_counter() - started
    summary = {
        "albums": total,
        "skipped": skipped,
        "done": sum(1 for result in completed if result["status"] == STATUS_DONE),
        "partial": sum(1 for result in completed if result["status"] == STATUS_PARTIAL),
        "failed": len(failures),
        "embedded": total_embedded,
        "elapsed_s": round(elapsed, 2),
    }
    if owns_db:
        db.close()
    emit(
        "Finished {done} done, {partial} partial, {failed} failed, {embedded} tracks in {elapsed}".format(
            done=summary["done"],
            partial=summary["partial"],
            failed=summary["failed"],
            embedded=summary["embedded"],
            elapsed=human_seconds(summary["elapsed_s"]),
        )
    )
    for failure in failures[:10]:
        emit(f"  failed: {failure.get('album')} — {failure.get('error')}")
    return summary


def _format_progress(
    finished: int,
    total: int,
    result: dict[str, Any],
    durations: list[float],
    workers: int,
) -> str:
    embedded = int(result.get("tracks_embedded") or 0)
    expected = int(result.get("tracks_expected") or 0)
    elapsed = float(result.get("elapsed_s") or 0.0)
    remaining = total - finished
    eta = "?"
    if durations:
        average = sum(durations) / len(durations)
        eta = human_seconds(average * remaining / max(1, workers))
    return (
        f"[{finished}/{total}] {result['status']:<9} "
        f"{(result.get('album') or '?')[:44]:<44} "
        f"{embedded}/{expected} tracks {human_seconds(elapsed):>7}  ETA {eta}"
    )
