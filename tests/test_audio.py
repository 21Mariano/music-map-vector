"""Decode tests. Uses a generated sine wave; skipped when ffmpeg is absent."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from musicmap.audio import decode_audio, decoded_duration_s

FFMPEG = shutil.which("ffmpeg")


@unittest.skipIf(FFMPEG is None, "ffmpeg is not on PATH")
class DecodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.wav = self.root / "sine.wav"
        subprocess.run(
            [
                FFMPEG,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2",
                "-ac",
                "2",
                "-ar",
                "44100",
                str(self.wav),
            ],
            check=True,
        )

    def test_decodes_to_16k_mono_float32(self) -> None:
        audio = decode_audio(self.wav)
        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(decoded_duration_s(audio), 2.0, delta=0.1)
        self.assertGreater(float(np.abs(audio).max()), 0.05)
        self.assertGreaterEqual(len(audio), 2 * 16000 - 160)

    def test_missing_file_raises_audio_error(self) -> None:
        from musicmap.audio import AudioError

        with self.assertRaises(AudioError):
            decode_audio(self.root / "nope.webm")


if __name__ == "__main__":
    unittest.main()
