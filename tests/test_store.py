"""Store tests: npz roundtrip and album state transitions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from musicmap.config import Config
from musicmap.store import StateDB, album_paths, load_album_artifacts, save_album_artifacts, save_npz_atomic


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cfg = Config(data_dir=self.root)

    def test_album_artifacts_roundtrip(self) -> None:
        paths = album_paths(self.cfg, "abc123")
        arrays = {
            "release_vec": np.arange(4, dtype=np.float32),
            "style_vec": np.arange(4, dtype=np.float32) + 1,
            "track_scores": np.zeros((2, 400), dtype=np.float32),
        }
        metadata = {"album": "Test", "tracks_embedded": 2}
        save_album_artifacts(paths, metadata, arrays)

        loaded_meta, loaded_arrays = load_album_artifacts(paths)
        self.assertEqual(loaded_meta, metadata)
        np.testing.assert_array_equal(loaded_arrays["release_vec"], arrays["release_vec"])
        self.assertEqual(loaded_arrays["track_scores"].shape, (2, 400))

    def test_incomplete_album_is_not_complete(self) -> None:
        paths = album_paths(self.cfg, "abc123")
        paths.root.mkdir(parents=True)
        (paths.root / "album.json").write_text("{}", encoding="utf-8")
        self.assertFalse(paths.complete())
        self.assertFalse(paths.is_done())

    def test_partial_artifacts_are_not_done(self) -> None:
        paths = album_paths(self.cfg, "abc123")
        save_album_artifacts(
            paths,
            {"status": "partial", "tracks_embedded": 1},
            {"release_vec": np.zeros(2, dtype=np.float32)},
        )
        self.assertTrue(paths.complete())
        self.assertFalse(paths.is_done())

        save_album_artifacts(
            paths,
            {"status": "done", "tracks_embedded": 2},
            {"release_vec": np.zeros(2, dtype=np.float32)},
        )
        self.assertTrue(paths.is_done())

    def test_save_npz_is_atomic_and_overwrites(self) -> None:
        path = self.root / "x.npz"
        save_npz_atomic(path, value=np.array([1.0], dtype=np.float32))
        save_npz_atomic(path, value=np.array([2.0], dtype=np.float32))
        with np.load(path) as data:
            np.testing.assert_array_equal(data["value"], [2.0])

    def test_state_transitions(self) -> None:
        db = StateDB(self.cfg.state_path)
        self.addCleanup(db.close)
        album = {
            "spotify_album_id": "album-1",
            "artist": "Artist",
            "album": "Album",
            "match_quality": "exact",
            "downloadable_tracks": 10,
        }
        db.start(album, "2026-01-01T00:00:00Z")
        self.assertEqual(db.get("album-1")["status"], "running")
        self.assertNotIn("album-1", db.done_ids())

        db.finish(
            {
                "spotify_album_id": "album-1",
                "status": "done",
                "tracks_expected": 10,
                "tracks_embedded": 10,
                "elapsed_s": 12.5,
                "error": None,
            },
            "2026-01-01T00:00:12Z",
        )
        row = db.get("album-1")
        self.assertEqual(row["status"], "done")
        self.assertEqual(row["tracks_embedded"], 10)
        self.assertIn("album-1", db.done_ids())
        self.assertEqual(db.summary()[0]["status"], "done")


if __name__ == "__main__":
    unittest.main()
