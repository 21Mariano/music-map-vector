"""Environment diagnostics and single-track benchmarking."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Config
from .util import ensure_dir, human_seconds

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"


def diagnose(cfg: Config) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []

    def add(status: str, name: str, detail: str) -> None:
        checks.append({"status": status, "name": name, "detail": detail})

    add(STATUS_OK, "python", sys.version.split()[0])

    # check ffmpeg availability
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        version = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True
        ).stdout.splitlines()[0]
        add(STATUS_OK, "ffmpeg", version)
    else:
        add(STATUS_FAIL, "ffmpeg", "not on PATH; decoding is impossible")

    # check yt-dlp availability
    try:
        import yt_dlp

        add(STATUS_OK, "yt-dlp", getattr(yt_dlp.version, "__version__", "unknown"))
    except ImportError as error:
        add(STATUS_FAIL, "yt-dlp", f"not importable: {error}")

    # check essentia availability
    try:
        import essentia  # noqa: F401
        from essentia.standard import TensorflowPredict2D  # noqa: F401

        add(STATUS_OK, "essentia", "TensorflowPredict2D available")
    except Exception as error:  # noqa: BLE001
        add(STATUS_FAIL, "essentia", f"not importable: {error}")

    # check models availability
    from .embed import GENRE_HEAD, RELEASE_MODEL, STYLE_MODEL

    for name, filename in (
        ("release model", RELEASE_MODEL),
        ("style model", STYLE_MODEL),
        ("genre head", GENRE_HEAD),
    ):
        path = cfg.models_dir / filename
        if path.exists():
            add(STATUS_OK, name, f"{path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        else:
            add(STATUS_FAIL, name, f"missing {path}")

    # check genre metadata availability
    if cfg.metadata_path.exists():
        import json

        with cfg.metadata_path.open(encoding="utf-8") as stream:
            classes = json.load(stream).get("classes") or []
        status = STATUS_OK if len(classes) == 400 else STATUS_WARN
        add(status, "genre metadata", f"{len(classes)} classes in {cfg.metadata_path.name}")
    else:
        add(STATUS_FAIL, "genre metadata", f"missing {cfg.metadata_path}")

    # check spotify credentials
    if cfg.spotify_client_id and cfg.spotify_client_secret:
        add(STATUS_OK, "spotify credentials", f"client_id={_mask(cfg.spotify_client_id)}")
    else:
        add(STATUS_FAIL, "spotify credentials", "SPOTIFY_CLIENT_ID/SECRET are not set")

    # check youtubemusicapi credentials
    if cfg.ytmusic_auth:
        exists = Path(cfg.ytmusic_auth).exists()
        add(STATUS_OK if exists else STATUS_WARN, "ytmusic auth", str(cfg.ytmusic_auth))
    else:
        add(STATUS_WARN, "ytmusic auth", "unauthenticated requests may be rate limited")

    # check cookies
    if cfg.cookies:
        exists = Path(cfg.cookies).exists()
        add(STATUS_OK if exists else STATUS_WARN, "cookies", str(cfg.cookies))

    # check scratch dir
    scratch = cfg.scratch_dir or cfg.data_dir
    try:
        probe_dir = ensure_dir(scratch / "work")
        probe = probe_dir / ".write-check"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        add(STATUS_OK, "scratch writable", str(probe_dir))
    except OSError as error:
        add(STATUS_FAIL, "scratch writable", f"{scratch}: {error}")

    # check free space
    try:
        usage = shutil.disk_usage(scratch)
        free_gb = usage.free / 1e9
        status = STATUS_OK if free_gb > 5 else STATUS_WARN
        add(status, "free space", f"{free_gb:.1f} GB at {scratch}")
    except OSError as error:
        add(STATUS_WARN, "free space", str(error))

    # check for WSL / 9p mount
    text = str(scratch)
    if os.name != "nt" and text.startswith("/mnt/") and cfg.scratch_dir is None:
        add(
            STATUS_WARN,
            "audio scratch",
            f"{text} is a Windows drive (9p). Use --scratch-dir on the Linux filesystem",
        )
    else:
        add(STATUS_OK, "audio scratch", text)

    # check CPU count
    add(
        STATUS_OK,
        "cpus",
        f"{os.cpu_count()} logical CPUs; album workers={cfg.workers}, "
        f"download workers={cfg.download_workers}",
    )
    return checks


def bench_track(cfg: Config, audio_path: Path, runs: int = 2) -> dict[str, Any]:
    from .audio import decode_audio, decoded_duration_s
    from .embed import get_embedders

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)
    
    embedders = get_embedders(cfg)
    samples: list[dict[str, float]] = []
    duration = 0.0

    for _ in range(max(1, runs)):
        import time

        start = time.perf_counter()
        audio = decode_audio(audio_path)
        decode_s = time.perf_counter() - start

        duration = decoded_duration_s(audio)
        output = embedders.run(audio)

        timings = {key: float(value) for key, value in output["timings"].items()}
        timings["decode_s"] = decode_s
        timings["total_s"] = decode_s + sum(output["timings"].values())
        
        samples.append(timings)

    mean = {
        key: sum(sample.get(key, 0.0) for sample in samples) / len(samples)
        for key in ("decode_s", "release_s", "style_s", "head_s", "total_s")
    }

    return {
        "audio": str(audio_path),
        "duration_s": round(duration, 2),
        "runs": len(samples),
        "mean": {key: round(value, 3) for key, value in mean.items()},
        "tracks_per_minute": round(60.0 / mean["total_s"], 2) if mean["total_s"] else 0.0,
        "human_per_track": human_seconds(mean["total_s"]),
    }


def _mask(value: str) -> str:
    return value[:4] + "…" + value[-2:] if len(value) > 8 else "set"
