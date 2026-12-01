"""Contract scoring shared by every entry point (single source of truth).

The decode/counting rules belong to the dinov3 worktree's ``protocol.py``; this module only
wraps them so that every script here counts the same way, in the same coordinate space.

Coordinate space (this bit was wrong in an earlier version and produced a bogus 175 px centre
distance): ``decode_rows`` returns both ``points`` and ``balls`` already scaled to
``protocol.INPUT_HW`` (288x512); the original pixels appear only through ``rows["size"]``.
``protocol.metrics`` rescales by ``size / INPUT_HW`` before matching, so the same scaling is
applied here -- points and balls together, never one without the other.
"""
import os
import sys
from pathlib import Path

# the directory holding the dinov3 worktree's ``protocol.py``; override with
# SHUTTLE_PROTOCOL_DIR when the package is pip-installed (the default is the sibling worktree)
_PROTOCOL_DIR = Path(os.environ.get("SHUTTLE_PROTOCOL_DIR") or (
    Path(__file__).resolve().parents[2] / "sport360_tracknetv5_dinov3" / "scripts"))
sys.dont_write_bytecode = True          # this repo is read-only for us
sys.path.insert(0, str(_PROTOCOL_DIR))

import protocol as P  # noqa: E402

PROTOCOL = P


def load_protocol():
    """The dinov3 worktree's contract module (already configured, checked below)."""
    if P.PROTOCOL != "ball_level_v2" or P.TOLERANCE_PX != 10.0 or P.THRESHOLD != 0.30 \
            or P.MAX_BALLS != 2:
        raise ValueError(f"unexpected contract {P.PROTOCOL!r} "
                         f"(threshold {P.THRESHOLD}, tolerance {P.TOLERANCE_PX}, "
                         f"max balls {P.MAX_BALLS})")
    return P


def counts_for(rows, points_map=None, max_balls=None):
    """Pooled counts of rows; ``points_map`` {(clip, frame): [[x, y], ...]} overrides points."""
    counts = {}
    limit = P.MAX_BALLS if max_balls is None else max_balls
    for r in rows:
        w, h = r["size"]
        sx, sy = w / P.INPUT_HW[1], h / P.INPUT_HW[0]
        pts = r["points"] if points_map is None else points_map.get((r["clip"], r["frame"]), [])
        P.match_frame(counts, [[x * sx, y * sy] for x, y in sorted(pts)[:limit]],
                      [[x * sx, y * sy] for x, y in r["balls"]], r["partial"])
    return counts


def rates_for(rows, points_map=None):
    return P.rates(counts_for(rows, points_map))


def table_rates(table):
    """{split: rows} -> {split: rates}."""
    return {split: rates_for(rows) for split, rows in table.items()}


def summary(table, sources):
    """Contract 选模分 / 总分 over {split: rows} (``sources`` = P.VALIDATION or P.TEST)."""
    return P.summary(table_rates(table), sources)
