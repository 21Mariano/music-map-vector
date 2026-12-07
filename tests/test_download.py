"""Download helper tests: filename discovery only, no network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from musicmap.download import cleanup_audio, find_audio


class FindAudioTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_returns_none_when_missing(self) -> None:
        self.assertIsNone(find_audio(self.directory, "abc"))

    def test_ignores_partial_downloads(self) -> None:
        (self.directory / "abc.webm.part").write_bytes(b"x")
        self.assertIsNone(find_audio(self.directory, "abc"))

    def test_returns_completed_file(self) -> None:
        (self.directory / "abc.webm").write_bytes(b"audio")
        self.assertEqual(find_audio(self.directory, "abc"), self.directory / "abc.webm")

    def test_prefers_largest_completed_file(self) -> None:
        (self.directory / "abc.webm").write_bytes(b"a" * 10)
        (self.directory / "abc.m4a").write_bytes(b"b" * 100)
        self.assertEqual(find_audio(self.directory, "abc"), self.directory / "abc.m4a")

    def test_cleanup_removes_directory(self) -> None:
        (self.directory / "abc.webm").write_bytes(b"audio")
        cleanup_audio(self.directory)
        self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
