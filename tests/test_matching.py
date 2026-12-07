"""Pure matching tests: no network, no models."""

from __future__ import annotations

import unittest

from musicmap.matching import AlbumCandidate, build_candidates, choose_album, match_tracks
from musicmap.util import normalize_title, normalize_track_title, track_match_score


class NormalizationTest(unittest.TestCase):
    def test_album_titles_lose_edition_markers(self) -> None:
        self.assertEqual(normalize_title("Abbey Road (Remastered 2009)"), "abbey road")
        self.assertEqual(normalize_title("Abbey Road (2019 Mix)"), "abbey road")
        self.assertEqual(normalize_title("Abbey Road (Super Deluxe Edition)"), "abbey road")
        self.assertEqual(normalize_title("The Beatles"), "the beatles")
        self.assertEqual(normalize_title("Sgt. Pepper's Lonely Hearts Club Band"), "sgt pepper s lonely hearts club band")

    def test_track_titles_lose_remaster_and_feat(self) -> None:
        self.assertEqual(normalize_track_title("Come Together - Remastered 2009"), "come together")
        self.assertEqual(normalize_track_title("Here Comes the Sun (2019 Mix)"), "here comes the sun")
        self.assertEqual(normalize_track_title("Something (feat. Nobody)"), "something")

    def test_track_match_ignores_edition_suffix(self) -> None:
        self.assertGreaterEqual(
            track_match_score("Come Together - Remastered 2009", "Come Together"), 0.99
        )


class AlbumChoiceTest(unittest.TestCase):
    def _spotify(self, total_tracks: int = 17, year: int = 1969) -> dict:
        return {
            "name": "Abbey Road (Remastered 2009)",
            "release_date": f"{year}-09-26",
            "total_tracks": total_tracks,
        }

    def test_prefers_track_count_over_first_result(self) -> None:
        candidates = [
            AlbumCandidate(
                browse_id="super-deluxe",
                title="Abbey Road (Super Deluxe Edition)",
                year=2019,
                title_score=1.0,
                track_count=40,
                track_delta=23,
                year_delta=50,
            ),
            AlbumCandidate(
                browse_id="remaster",
                title="Abbey Road (Remastered 2009)",
                year=2009,
                title_score=1.0,
                track_count=17,
                track_delta=0,
                year_delta=40,
            ),
            AlbumCandidate(
                browse_id="mix",
                title="Abbey Road (2019 Mix)",
                year=2019,
                title_score=1.0,
                track_count=17,
                track_delta=0,
                year_delta=50,
            ),
        ]
        match = choose_album(self._spotify(), candidates)
        self.assertEqual(match.quality, "exact")
        self.assertEqual(match.yt["browse_id"], "remaster")

    def test_edition_when_only_different_track_count_exists(self) -> None:
        candidates = [
            AlbumCandidate(
                browse_id="mix",
                title="Abbey Road (2019 Mix)",
                year=2019,
                title_score=1.0,
                track_count=17,
                track_delta=3,
                year_delta=50,
            )
        ]
        match = choose_album(self._spotify(total_tracks=14), candidates)
        self.assertEqual(match.quality, "edition")
        self.assertEqual(match.yt["browse_id"], "mix")

    def test_unmatched_never_returns_first_result(self) -> None:
        candidates = [
            AlbumCandidate(
                browse_id="unrelated",
                title="Some Other Album",
                year=2001,
                title_score=0.2,
            )
        ]
        match = choose_album(self._spotify(), candidates)
        self.assertFalse(match.matched)
        self.assertIsNone(match.yt)
        self.assertEqual(match.quality, "unmatched")

    def test_build_candidates_skips_dissimilar_titles(self) -> None:
        spotify = self._spotify()
        yt_albums = [
            {"browseId": "abbey", "title": "Abbey Road (2019 Mix)", "year": "2019"},
            {"browseId": "other", "title": "Help! (Remastered 2009)", "year": "1965"},
        ]
        seen: list[str] = []

        def fetch(browse_id: str) -> dict:
            seen.append(browse_id)
            return {"trackCount": 17}

        candidates = build_candidates(spotify, yt_albums, fetch)
        self.assertEqual([candidate.browse_id for candidate in candidates], ["abbey"])
        self.assertEqual(seen, ["abbey"])
        self.assertEqual(candidates[0].track_delta, 0)


class TracklistMatchTest(unittest.TestCase):
    def _spotify_tracks(self) -> list[dict]:
        return [
            {"title": "Come Together - Remastered 2009", "duration_s": 259, "disc_number": 1, "track_number": 1},
            {"title": "Something - Remastered 2009", "duration_s": 182, "disc_number": 1, "track_number": 2},
            {"title": "Maxwell's Silver Hammer - Remastered 2009", "duration_s": 207, "disc_number": 1, "track_number": 3},
        ]

    def test_matches_by_title_and_duration(self) -> None:
        yt_tracks = [
            {"title": "Come Together", "duration_s": 259, "video_id": "a"},
            {"title": "Something", "duration_s": 182, "video_id": "b"},
            {"title": "Maxwell's Silver Hammer", "duration_s": 207, "video_id": "c"},
        ]
        result = match_tracks(self._spotify_tracks(), yt_tracks)
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual([match.yt["video_id"] for match in result.matches], ["a", "b", "c"])
        self.assertEqual(result.unmatched, [])

    def test_reports_partial_coverage(self) -> None:
        yt_tracks = [{"title": "Come Together", "duration_s": 259, "video_id": "a"}]
        result = match_tracks(self._spotify_tracks(), yt_tracks)
        self.assertAlmostEqual(result.coverage, 1 / 3)
        self.assertEqual(len(result.unmatched), 2)

    def test_does_not_reuse_one_yt_track(self) -> None:
        spotify = [
            {"title": "Song", "duration_s": 100, "disc_number": 1, "track_number": 1},
            {"title": "Song", "duration_s": 100, "disc_number": 1, "track_number": 2},
        ]
        yt_tracks = [{"title": "Song", "duration_s": 100, "video_id": "only"}]
        result = match_tracks(spotify, yt_tracks)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.coverage, 0.5)


if __name__ == "__main__":
    unittest.main()
