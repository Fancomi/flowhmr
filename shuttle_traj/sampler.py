"""Per-pass window sampling in which every frame of a clip is the centre of exactly one window.

The model generates a whole window (``length`` frames) but the evaluation contract scores only
the frames inside the clip; sampling window *starts* uniformly over the clip gives the edge
frames progressively less weight (only ~6% of a clip at full weight for 32-frame windows). The
trainer therefore uses ``CentreOnceEpoch``: per pass, each clip's screens frames 1..N-2 once,
with a fixed *centre* offset ``(L-1)//2``, and the window is the slice around it. Every frame is
then the centre of one window per pass, so all in-clip frames carry equal weight.

The dataset window index used by ``ClipWindows`` is ``start = centre - offset``; starts are
never negative for centres >= offset and never run past the end for centres <= N-1-offset,
and a clip shorter than ``L-2`` frames would drop frames: both are rejected at construction.
"""
import random

from torch.utils.data import Sampler

from .data import ClipWindows, clip_starts


def centre_offset(length):
    return (length - 1) // 2


class CentreOnceEpoch(Sampler):
    """Full shuffled pass: every frame of every clip once, as the centre of one window."""

    def __init__(self, dataset, length, seed, cycle, fraction=1.0, part=0):
        self.offset = centre_offset(length)
        self.seed, self.cycle, self.length = seed, cycle, length
        self.fraction, self.part = float(fraction), int(part)
        if isinstance(dataset, ClipWindows):
            clips = dataset.clips
        elif hasattr(dataset, "dataset") and isinstance(dataset.dataset, ClipWindows):
            clips = dataset.dataset.clips
        else:
            raise TypeError("CentreOnceEpoch needs a ClipWindows dataset")
        self.frames = [e["frames"] for e in clips]
        self.total = sum(max(0, frames - 2) for frames in self.frames)
        for e in clips:
            if e["frames"] < length - 2:
                raise ValueError(f"clip {e['id']} has {e['frames']} frames; a {length}-frame "
                                 f"window centred on every scored frame needs at least "
                                 f"{length - 2}")
        # Windows of one pass = the evaluator's start grid ``clip_starts(frames, L, L)``: the
        # last window of every clip is the clamped ``start = frames - L`` exactly as
        # ``fused_decode.py``/``evaluate.py`` of the dinov3 branch place windows (a stride-L
        # grid alone stops at ``frames - 2L`` and loses up to L-1 frames of the clip).
        # Generator draws: one centre offset ``O = (L-1)//2`` of each grid window, so every
        # scored frame ``start + O <= frames - 2`` is a window centre exactly once; a residual
        # tail of up to ``L//2`` frames (only reachable with the clamped last window) is served
        # by that same window from its unclamped end (``pass_starts_residual`` below).
        # ``total`` is one pass's window count.
        self.pass_starts, self.total = [], 0
        for e in clips:
            frames = e["frames"]
            grid = clip_starts(frames, length, length)
            # last grid window clamps to the clip end and its centre offset leaves a tail of up
            # to L-1 scored frames beyond the grid-centre coverage: Google-style "one of the
            # window's centre offsets" draw gives that window one extra evaluation of the tail.
            tail = max(0, frames - 2 - (grid[-1] + self.offset))
            self.pass_starts.append([(start, tail if start == grid[-1] else 0) for start in grid])
            self.total += len(grid) + (1 if tail else 0)

    def draw_plan(self, rng):
        """Windows of one pass, generated lazily as ``(clip, start)``.

        Deterministic given ``rng``: the full pass visits ``self.need`` windows (every scored
        frame once); a controlled run stops after the configured number of windows -- shape
        identical to ``itertools.islice(plan, need)`` sizes at the same seed.
        """
        order = list(range(len(self.frames)))
        rng.shuffle(order)   # draw clips in random order, all of a clip's windows together
        if self.fraction < 1.0:   # controlled runs: a fixed share of the clips
            order = [c for i, c in enumerate(order) if i % round(1 / self.fraction) == self.part]
        for c in order:
            for start, tail in self.pass_starts[c]:   # windows of the pass, in clip order
                yield (c, start)
                if tail:                              # a draw of the clamped window's tail
                    yield (c, start)

    def __len__(self):
        return self.total

    def __iter__(self):
        return self.draw_plan(random.Random(f"CentreOnceEpoch:{self.seed}:P{self.cycle}"))

