"""Clip dataset for whole-video shuttle trajectories: frames -> [T, K*3] flow targets.

Adapted from FlowHMR's stage-1 video webdataset (``flowhmr/datasets/v2m_generation``): the
clip is now a whole badminton sequence and the motion latent is K trajectory slots.

Inputs are the cached 288x512 frames of the sport360_tracknetv5 ``dinov3-convnext-encoder``
branch (``cache/shuttle4_round6_frames/<clip id>/<frame:06d>.png``); labels are the manifest's
per-frame ball lists (``balls``, original pixels). Clip -> frame subscript stays in original
pixels.

Trajectory slots inside a window: slot k follows the k-th already-active shuttle; a new ball
takes a free slot. Two balls at once is the maximum of the evaluation contract
(``protocol.MAX_BALLS = 2``), and the data here never has more. When a slot stops being
observed it keeps its last position with visibility 0, so the target is a full [T, K, 3]
array for every window -- this is also what the network outputs for the whole clip.
"""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .flow import to_flow

cv2.setNumThreads(1)
K_SLOTS = 2


def assign_slots(balls, slots=K_SLOTS, width=1, height=1):
    """Per-frame ball lists (original px) -> float32 [T, slots, 3] (x, y, visibility) in [0, 1]."""
    out = np.zeros((len(balls), slots, 3), np.float32)
    last = [None] * slots
    for t, row in enumerate(balls):
        assigned = {}
        taken = set()
        for slot in range(slots):
            if last[slot] is None or len(assigned) >= len(row):
                continue
            dist = [float("inf") if j in taken else
                    float(np.hypot(last[slot][0] - x / width, last[slot][1] - y / height))
                    for j, (x, y) in enumerate(row)]
            j = int(np.argmin(dist))
            if dist[j] <= 1.0:
                assigned[slot] = j
                taken.add(j)
        free = [j for j in range(len(row)) if j not in taken]
        for slot in range(slots):
            if slot in assigned or not free:
                continue
            assigned[slot] = free.pop(0)
        for slot in range(slots):
            if slot in assigned:
                x, y = row[assigned[slot]]
                pos = (min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0))
                last[slot] = pos
                out[t, slot] = (pos[0], pos[1], 1.0)
            elif last[slot] is not None:
                out[t, slot] = (last[slot][0], last[slot][1], 0.0)
    return out


def clip_starts(frames, length, stride):
    """Window starts ``start <= max(0, frames - length)``, the last one clamped to the clip end
    (the dinov3 branch's decode semantics). A clip shorter than ``length`` gets the single start
    0, whose decode sample is padded; callers that need real content
    (``sampler.CentreOnceEpoch``) reject such clips themselves."""
    return list(range(0, max(1, frames - length + 1), stride))


class ClipWindows(Dataset):
    """``length`` consecutive frames starting at ``stride`` steps (overlap or not).

    Items are clips in manifest order, then windows in time order, so the decode can rebuild
    whole-clip trajectories from the returned ``(clip, start)`` indices.
    """

    def __init__(self, manifest, cache, splits, length=32, stride=32, flip=False, train=False,
                 seed=0):
        self.clips = [e for e in manifest["clips"] if e["split"] in splits]
        self.cache = str(cache)
        self.hw = tuple(manifest["input_hw"])
        self.length, self.train, self.seed = int(length), bool(train), int(seed)
        self.flip = bool(flip and train)
        self.index = [(c, s) for c, e in enumerate(self.clips)
                      for s in clip_starts(e["frames"], self.length, int(stride))]
        if not self.index:
            raise ValueError(f"no {length}-frame windows in splits {sorted(splits)}")
        self.balls = [e["balls"] for e in self.clips]
        self.target = [assign_slots(row, K_SLOTS, e["width"], e["height"])
                       for row, e in zip(self.balls, self.clips)]

    def __len__(self):
        return len(self.index)

    def sliding(self, key):
        """Item index of the ``length``-frame window that starts at sliding index ``start``.

        The training sampler (``sampler.CentreOnceEpoch``) picks a window per centre frame:
        item ``(clip, start)`` has that window at offset ``(length-1)//2``, for any start such
        that this window stays inside the clip, even if ``stride`` would not generate it.
        """
        c, start = key
        e = self.clips[c]
        if not 0 <= c < len(self.clips) or not 0 <= start <= e["frames"] - self.length:
            raise IndexError(f"no {self.length}-frame window at {c}:{start}")
        return (c, start)

    def __getitem__(self, item):
        # integer = position in ``self.index`` (sequential eval loaders); tuple = sliding key
        # ``(clip, start)`` (the training sampler)
        c, start = self.index[item] if isinstance(item, int) else self.sliding(item)
        e = self.clips[c]
        h, w = self.hw
        frames = np.empty((self.length, h, w, 3), np.uint8)
        for k in range(self.length):
            frame = start + k
            if frame >= e["frames"]:            # padded window at the clip end
                frames[k] = frames[k - 1]
                continue
            image = cv2.imread(f"{self.cache}/{e['id']}/{frame:06d}.png")
            if image is None or image.shape[:2] != (h, w):
                raise ValueError(f"bad cache frame {e['id']}:{frame}")
            frames[k] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        target = self.target[c][start:start + self.length].copy()
        if len(target) < self.length:
            pad = np.zeros((self.length - len(target), K_SLOTS, 3), np.float32)
            target = np.concatenate([target, pad], 0)
        # per-window but epoch-addressable flip: the same clip/start flips the same way each
        # pass (independent of worker order), so passes stay comparable draws
        if self.flip and np.random.default_rng(
                [self.seed, self.seed * 1000003 + start, c]).random() < 0.5:
            frames = frames[:, :, ::-1].copy()
            target[..., 0] = 1.0 - target[..., 0]
        return {"frames": torch.from_numpy(frames.transpose(0, 3, 1, 2).copy()) /
                torch.tensor(255.0, dtype=torch.float32),
                "target": to_flow(torch.from_numpy(target)),
                "clip": e["id"], "start": start}
