"""Assembly and selection tests with fabricated artifacts (no network, no models)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from musicmap.assemble import assemble
from musicmap.config import Config
from musicmap.runner import select_albums
from musicmap.store import album_paths, save_album_artifacts
from musicmap.util import write_jsonl


def _album(album_id: str, artist: str = "Artist", tracks: int = 2) -> dict:
    return {
        "spotify_album_id": album_id,
        "artist": artist,
        "album": f"Album {album_id}",
        "release_date": "2001-01-01",
        "year": 2001,
        "total_tracks": tracks,
        "match_quality": "exact",
        "yt_album_browse_id": f"yt-{album_id}",
        "yt_album_title": f"Album {album_id}",
        "coverage": 1.0,
        "tracks": [
            {"position": index + 1, "title": f"Song {index + 1}", "video_id": f"v{album_id}{index}"}
            for index in range(tracks)
        ],
    }


class AssembleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cfg = Config(data_dir=Path(self._tmp.name))

    def _write_album(self, album: dict) -> None:
        paths = album_paths(self.cfg, album["spotify_album_id"])
        tracks = len(album["tracks"])
        metadata = {
            **{key: album[key] for key in ("spotify_album_id", "artist", "album", "match_quality")},
            "release_date": album["release_date"],
            "year": album["year"],
            "total_tracks": album["total_tracks"],
            "yt_album_title": album["yt_album_title"],
            "tracks_embedded": tracks,
            "tracks_expected": tracks,
            "diversity": 0.1,
            "top_styles": [{"style": "rock", "score": 0.5}],
            "patch_hop": 0,
            "tracks": [
                {"position": index + 1, "title": f"Song {index + 1}", "video_id": f"v{index}", "embedded": True}
                for index in range(tracks)
            ],
        }
        arrays = {
            "release_vec": np.ones(4, dtype=np.float32),
            "style_vec": np.ones(4, dtype=np.float32) * 2,
            "genre400": np.ones(4, dtype=np.float32) * 3,
            "track_release": np.ones((tracks, 4), dtype=np.float32),
            "track_style": np.ones((tracks, 4), dtype=np.float32),
            "track_genre400": np.ones((tracks, 4), dtype=np.float32),
        }
        save_album_artifacts(paths, metadata, arrays)

    def test_assembles_only_complete_albums(self) -> None:
        albums = [_album("a"), _album("b", tracks=3), _album("c")]
        write_jsonl(self.cfg.catalog_path, albums)
        self._write_album(albums[0])
        self._write_album(albums[1])

        manifest = assemble(self.cfg)
        self.assertEqual(manifest["albums"], 2)
        self.assertEqual(manifest["tracks"], 5)
        self.assertEqual(manifest["missing_albums"], ["c"])
        self.assertEqual(manifest["dimensions"], {"release": 4, "style": 4, "genres": 4})

        release = np.load(self.cfg.assembled_dir / "album_release.npy")
        tracks = np.load(self.cfg.assembled_dir / "track_release.npy")
        self.assertEqual(release.shape, (2, 4))
        self.assertEqual(tracks.shape, (5, 4))
        self.assertEqual(
            [row["spotify_album_id"] for row in _read(self.cfg.assembled_dir / "albums.jsonl")],
            ["a", "b"],
        )

    def test_missing_catalog_fails(self) -> None:
        with self.assertRaises(FileNotFoundError):
            assemble(self.cfg)


class SelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = Config()
        self.catalog = [
            _album("a", artist="The Beatles"),
            _album("b", artist="Radiohead"),
            _album("c", artist="The Beatles"),
        ]

    def test_filter_by_artist_substring(self) -> None:
        selected = select_albums(self.cfg, self.catalog, artists=["beatles"])
        self.assertEqual([album["spotify_album_id"] for album in selected], ["a", "c"])

    def test_filter_by_album_id_and_limit(self) -> None:
        selected = select_albums(self.cfg, self.catalog, album_ids=["b", "c"], limit=1)
        self.assertEqual([album["spotify_album_id"] for album in selected], ["b"])


def _read(path: Path) -> list[dict]:
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


if __name__ == "__main__":
    unittest.main()
