"""Whole-clip trajectory filtering of per-frame detector points.

A shuttle is a trajectory; a point that belongs to no consistent track is a false detection and
a short gap inside a real track is a miss. The filter links points across frames with a
constant-velocity prediction (greedy nearest within ``gate`` input pixels, up to ``max_slots``
simultaneous shuttles) and keeps only tracks of at least ``min_len`` frames, optionally filling
gaps of up to ``fill`` frames.

Coordinates: input space of ``protocol.INPUT_HW`` (288x512), i.e. the space of
``decode_rows``' ``points``/``balls``. The contract then rescales by ``size`` before matching.
"""
import numpy as np

# chosen on the contract's validation splits only; scored once on the held-out test splits
SETTING = {"min_len": 6, "fill": 0, "gate": 48.0, "max_gap": 2, "max_slots": 2}


def build_tracks(rows_in_clip, gate=SETTING['gate'], max_slots=SETTING['max_slots'],
                 max_gap=SETTING['max_gap']):
    by_frame = {}
    for r in rows_in_clip:
        by_frame.setdefault(r["frame"], []).extend(r["points"])
    tracks, active = [], []
    for frame in sorted(by_frame):
        points, used, still = by_frame[frame], set(), []
        for index, last_frame, last_point, velocity in active:
            if frame - last_frame > max_gap:
                continue
            predicted = (last_point[0] + velocity[0] * (frame - last_frame),
                         last_point[1] + velocity[1] * (frame - last_frame))
            best, best_dist = None, gate
            for j, p in enumerate(points):
                if j in used:
                    continue
                d = float(np.hypot(p[0] - predicted[0], p[1] - predicted[1]))
                if d < best_dist:
                    best, best_dist = j, d
            if best is None:
                continue
            used.add(best)
            p = points[best]
            velocity = ((p[0] - last_point[0]) / (frame - last_frame),
                        (p[1] - last_point[1]) / (frame - last_frame))
            tracks[index].append((frame, p[0], p[1]))
            still.append((index, frame, p, velocity))
        for j, p in enumerate(points):
            if j in used or len(still) >= max_slots:
                continue
            tracks.append([(frame, p[0], p[1])])
            still.append((len(tracks) - 1, frame, p, (0.0, 0.0)))
        active = still
    return tracks


def apply_tracks(tracks, min_len=SETTING['min_len'], fill=SETTING['fill']):
    per_frame = {}
    for track in tracks:
        if len(track) < min_len:
            continue
        for i, (frame, x, y) in enumerate(track):
            per_frame.setdefault(frame, []).append([x, y])
            if fill and i + 1 < len(track):
                nxt = track[i + 1]
                gap = nxt[0] - frame - 1
                if 0 < gap <= fill:
                    for k in range(1, gap + 1):
                        t = k / (gap + 1)
                        per_frame.setdefault(frame + k, []).append(
                            [x + (nxt[1] - x) * t, y + (nxt[2] - y) * t])
    return per_frame


def clean_clip_rows(rows_of_clip, setting=None, keep_undecided=False):
    """Rows of one clip -> the same rows with ``points`` replaced by the surviving track points.

    Frames on which the filter has an opinion (some track reached them) get the filtered points;
    frames it never touches keep ``[]`` -- a dropped frame must not fall back to the raw points.
    """
    s = dict(SETTING, **(setting or {}))
    per_frame = apply_tracks(build_tracks(rows_of_clip, s["gate"], s["max_slots"], s["max_gap"]),
                             s["min_len"], s["fill"])
    out = []
    for r in rows_of_clip:
        out.append(dict(r, points=per_frame.get(r["frame"], [])))
    return out


def clean(rows, setting=None):
    """``decode_rows`` output -> the same rows, points filtered by whole-clip trajectories."""
    clips = {}
    for r in rows:
        clips.setdefault(r["clip"], []).append(r)
    out = []
    for clip, clip_rows in clips.items():
        out.extend(clean_clip_rows(clip_rows, setting))
    return out


def best_setting(split_rows, score):
    """Pick ``min_len/fill/gate/max_gap`` on validation rows (``score(split) -> float``, lower
    is better). ``split_rows`` = {split: cleaned-able rows}. Test rows are never looked at."""
    import itertools
    best = None
    for min_len, fill, gate, max_gap in itertools.product([2, 3, 4, 5, 6, 8, 10], [0, 1, 2],
                                                          [32.0, 48.0, 64.0], [2, 4, 6]):
        setting = {"min_len": min_len, "fill": fill, "gate": gate, "max_gap": max_gap}
        value = score({s: clean(rows, setting) for s, rows in split_rows.items()})
        if best is None or value < best[0]:
            best = (value, setting)
    return best[1], best[0]
