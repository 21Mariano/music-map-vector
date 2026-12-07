"""Aggregation tests: pure numpy, no TensorFlow."""

from __future__ import annotations

import unittest

import numpy as np

from musicmap.embed import (
    aggregate_patches,
    aggregate_tracks,
    album_diversity,
    l2_normalize_rows,
    mean_album_scores,
    mean_track_scores,
    top_styles,
)


class AggregationTest(unittest.TestCase):
    def test_patch_aggregation_matches_manual_normalization(self) -> None:
        patches = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
        result = aggregate_patches(patches)
        normalized = np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32)
        expected = normalized.mean(axis=0)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(result, expected, rtol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=6)

    def test_album_aggregation_is_mean_then_l2(self) -> None:
        tracks = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        result = aggregate_tracks(tracks)
        np.testing.assert_allclose(result, [0.70710677, 0.70710677], rtol=1e-6)

    def test_diversity_is_zero_for_identical_tracks(self) -> None:
        track = np.array([0.6, 0.8], dtype=np.float32)
        tracks = np.stack([track, track])
        album = aggregate_tracks(tracks)
        self.assertAlmostEqual(album_diversity(tracks, album), 0.0, places=6)

    def test_scores_mean_per_patch_and_per_track(self) -> None:
        patch_scores = np.array([[0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
        np.testing.assert_allclose(mean_track_scores(patch_scores), [0.3, 0.7])
        album = mean_album_scores(np.array([[0.3, 0.7], [0.5, 0.5]], dtype=np.float32))
        np.testing.assert_allclose(album, [0.4, 0.6])

    def test_top_styles_are_sorted_desc(self) -> None:
        profile = np.array([0.1, 0.9, 0.5], dtype=np.float32)
        styles = top_styles(profile, ["a", "b", "c"], top_k=2)
        self.assertEqual([entry["style"] for entry in styles], ["b", "c"])
        self.assertGreater(styles[0]["score"], styles[1]["score"])

    def test_zero_vector_is_stable(self) -> None:
        result = l2_normalize_rows(np.zeros((2, 3), dtype=np.float32))
        self.assertTrue(np.allclose(result, 0.0))


if __name__ == "__main__":
    unittest.main()
