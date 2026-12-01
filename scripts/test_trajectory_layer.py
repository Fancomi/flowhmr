"""Unit tests of the trajectory layer and its contract scoring (no GPU, no model weights):

    python -m unittest scripts.test_trajectory_layer -v

They pin the behaviour the delivered numbers rely on: association of moving points into tracks,
separation of simultaneous shuttles, dropping of short false tracks, gap filling, per-clip
isolation, and the exact 10 px / 2-ball counting of ``ball_level_v2``.
"""
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shuttle_tracks as st  # noqa: E402
from shuttle_tracks.layer import apply_tracks, build_tracks  # noqa: E402
from shuttle_tracks.scoring import counts_for, rates_for  # noqa: E402


def rows(points_per_frame, clip="c", size=(1280, 720)):
    """Rows shaped like ``fused_decode.decode_rows``: points/balls in 288x512 input space."""
    return [{"clip": clip, "frame": f, "size": list(size), "partial": False,
             "points": [list(p) for p in points], "balls": [list(p) for p in points]}
            for f, points in points_per_frame.items()]


class Association(unittest.TestCase):
    def test_linear_track_is_one_track(self):
        per_frame = {f: [(40 + 4 * f, 30 + 2 * f)] for f in range(12)}
        tracks = build_tracks(rows(per_frame))
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(tracks[0]), 12)

    def test_two_shuttles_stay_separate(self):
        per_frame = {f: [(20 + 2 * f, 10.0), (100 - 2 * f, 110.0)] for f in range(10)}
        tracks = build_tracks(rows(per_frame))
        self.assertEqual(len(tracks), 2)
        self.assertEqual(sorted(len(t) for t in tracks), [10, 10])
        for track in tracks:
            xs = [p[1] for p in track]
            monotone = all(b >= a for a, b in zip(xs, xs[1:])) or \
                all(b <= a for a, b in zip(xs, xs[1:]))
            self.assertTrue(monotone, xs)

    def test_clips_do_not_mix(self):
        a = rows({f: [(20.0 + f, 5.0)] for f in range(6)}, clip="a")
        b = rows({f: [(100.0 - f, 105.0)] for f in range(6)}, clip="b")
        for r in st.clean(a + b):
            if not r["points"]:
                continue
            x, y = r["points"][0]
            self.assertGreater(x, y) if r["clip"] == "a" else self.assertLess(x, y)


class Filtering(unittest.TestCase):
    def test_short_false_track_is_dropped(self):
        per_frame = {f: [(40 + 3 * f, 30.0)] for f in range(10)}
        per_frame[4] = [(40 + 12, 30.0), (300.0, 150.0)]     # isolated false point
        clean = st.clean(rows(per_frame))
        self.assertNotIn([300.0, 150.0], [p for r in clean for p in r["points"]])

    def test_fill_interpolates_only_with_the_flag(self):
        per_frame = {f: [(50 + 4 * f, 50.0)] for f in range(10)}
        del per_frame[5]
        tracks = build_tracks(rows(per_frame))
        filled = apply_tracks(tracks, min_len=1, fill=1)
        plain = apply_tracks(tracks, min_len=1, fill=0)
        self.assertIn(5, filled)
        self.assertAlmostEqual(filled[5][0][0], 70.0, places=6)
        self.assertNotIn(5, plain)

    def test_default_setting_is_the_validated_one(self):
        self.assertEqual(st.SETTING["min_len"], 6)
        self.assertEqual(st.SETTING["gate"], 48.0)
        self.assertEqual(st.SETTING["fill"], 0)


class Scoring(unittest.TestCase):
    def test_counts_one_hit_and_one_miss(self):
        rows_ = [{"clip": "c", "frame": f, "size": [1280, 720], "partial": False,
                  "points": [[100.0, 50.0]] if f == 1 else [],
                  "balls": [[100.0, 50.0]] if f in (1, 2) else []} for f in (1, 2)]
        counts = counts_for(rows_)
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"]), (1, 0, 1))

    def test_tolerance_boundary(self):
        """10 original px on a 1280-wide frame is 4 input px; 3 px in must hit, 6 px must not."""
        def row(offset):
            return [{"clip": "c", "frame": 1, "size": [1280, 720], "partial": False,
                     "points": [[100.0 + offset, 50.0]], "balls": [[100.0, 50.0]]}]
        self.assertEqual(counts_for(row(3.0))["fp"], 0)
        self.assertEqual(counts_for(row(6.0))["fp"], 1)

    def test_two_ball_frame_is_counted_once_each(self):
        row = [{"clip": "c", "frame": 1, "size": [1280, 720], "partial": False,
                "points": [[100.0, 50.0], [200.0, 60.0]],
                "balls": [[100.0, 50.0], [200.0, 60.0]]}]
        counts = counts_for(row)
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"]), (2, 0, 0))
        self.assertEqual(counts["multi_tp"], 2)


if __name__ == "__main__":
    unittest.main()
