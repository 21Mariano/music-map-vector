"""Audio decoding through ffmpeg (no intermediate audio file)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .util import LOGGER_NAME

log = logging.getLogger(f"{LOGGER_NAME}.audio")

SAMPLE_RATE = 16000


class AudioError(RuntimeError):
    pass


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def decode_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 at ``sample_rate``."""

    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise AudioError("ffmpeg is not on PATH")
    
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-sn",
        "-dn",
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]

    process = subprocess.run(command, capture_output=True)
    if process.returncode != 0:
        stderr = process.stderr.decode("utf-8", errors="replace").strip()
        raise AudioError(f"ffmpeg could not decode {path.name}: {stderr[:300]}")
    
    audio = np.frombuffer(process.stdout, dtype=np.float32)
    if audio.size < sample_rate:
        raise AudioError(f"Decoded audio for {path.name} is empty or shorter than 1 s")
    
    return audio.copy()


def decoded_duration_s(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    return len(audio) / float(sample_rate)
