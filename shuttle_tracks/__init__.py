"""Installable trajectory layer for the ball_level_v2 contract (no GPU, no model weights).

The detector stays whatever produced the points; this package links them into whole-clip
trajectories and drops the ones too short to be real, which on the project's two validated
baselines is worth ~1.1-1.7 points of 总分 (13.07% -> 11.92%, 15.90% -> 14.25%).

  import shuttle_tracks
  # rows: what scripts/fused_decode.decode_rows returns ({"clip", "frame", "size", "points",
  # "balls", "partial"} per scored frame, points relation to 288x512 input pixels)
  clipped = shuttle_tracks.clean(rows)          # rows carrying the filtered points

  # sweep a detector's cached rows: pick on validation, confirm once on test
  python -m shuttle_tracks.sweep --help
"""
from .layer import SETTING, clean, clean_clip_rows, best_setting  # noqa: F401

__all__ = ["clean", "clean_clip_rows", "best_setting", "SETTING"]
