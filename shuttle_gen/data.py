"""Whole-clip windows over cached candidate tokens (runs/cands) -> generator batches.

Per clip (contract frames 1..N-2, contiguous): candidates [F, N_CAND, 3+64] and the annotated
balls (288x512 input px). Targets are K trajectory slots (``shuttle_traj.data.assign_slots``):
(x, y, visibility) per frame, x/y in [0, 1], an unobserved slot keeps its last position with
visibility 0. A window is ``length`` consecutive frames; clips shorter than that are padded and
the padded frames are masked out (``frame_mask``).
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from shuttle_traj.data import assign_slots

H, W = 288, 512
K_SLOTS = 2


def load_split(cands_dir, split):
    """-> list of clips {"id", "rows" (contract rows), "cands" [F, N, C] float16}."""
    rows = json.loads((Path(cands_dir) / f"{split}.json").read_text())
    cands = np.load(Path(cands_dir) / f"{split}.npy")
    clips, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["clip"] != rows[start]["clip"]:
            frames = [r["frame"] for r in rows[start:i]]
            if frames != list(range(frames[0], frames[0] + len(frames))):
                raise ValueError(f"non-contiguous rows in {rows[start]['clip']}")
            clips.append({"id": rows[start]["clip"], "rows": rows[start:i],
                          "cands": cands[start:i]})
            start = i
    return clips


def clip_target(clip, slots=K_SLOTS):
    """[F, K, 3] float32 slots in [0, 1] from the rows' balls (input px)."""
    return assign_slots([r["balls"] for r in clip["rows"]], slots, W, H)


def normalise_cands(c):
    """float16 [.., N, 3+64] (x px, y px, heat, feat) -> float32 with x, y in [0, 1]."""
    c = c.astype(np.float32)
    c[..., 0] /= W
    c[..., 1] /= H
    return c


class GenWindows(Dataset):
    """Items: {"cands" [T,N,C], "cand_mask" [T,N], "target" [T,K,3] in [-1,1], "frame_mask" [T],
    "partial" [T] (a real ball may be unlabelled on this frame)}.

    ``train``: windows start at random offsets (``seed`` + epoch via ``set_epoch``), and
    candidates are perturbed (``drop``: zero a candidate; heat jitter) so the generator does not
    rely on the detector being as clean as on its own training data.
    ``extra``: alternative candidate arrays per clip (aligned with ``clips``, e.g. from earlier
    detector checkpoints, whose train-set candidates are as noisy as the released detector's on
    held-out data); each train window draws its candidates uniformly from [own] + extra.
    Eval: windows at ``stride`` (every frame covered); ``index`` keeps (clip, start).
    """

    def __init__(self, clips, length=64, stride=32, train=False, drop=0.0, seed=0,
                 slots=K_SLOTS, extra=()):
        self.clips, self.length, self.train, self.drop = clips, int(length), train, float(drop)
        self.extra = [[c["cands"] for c in e] for e in extra]
        for e in extra:
            if [c["id"] for c in e] != [c["id"] for c in clips] or any(
                    len(a["cands"]) != len(b["cands"]) for a, b in zip(e, clips)):
                raise ValueError("extra candidates not aligned with the clips")
        self.targets = [clip_target(c, slots) for c in clips]
        self.seed, self.epoch = int(seed), 0
        self.index = []
        for ci, c in enumerate(clips):
            n = len(c["rows"])
            starts = list(range(0, max(1, n - self.length + 1), int(stride)))
            if n > self.length and starts[-1] != n - self.length:
                starts.append(n - self.length)
            self.index += [(ci, s) for s in starts]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, start = self.index[i]
        clip, n, t = self.clips[ci], len(self.clips[ci]["rows"]), self.length
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None
        if self.train and n > t:
            start = int(np.clip(start + rng.integers(-t // 2, t // 2 + 1), 0, n - t))
        end = min(n, start + t)
        source = clip["cands"]
        if self.train and self.extra:
            j = int(rng.integers(len(self.extra) + 1))
            source = source if j == 0 else self.extra[j - 1][ci]
        cands = normalise_cands(source[start:end])
        target = self.targets[ci][start:end].copy()
        valid = end - start
        if valid < t:
            cands = np.concatenate([cands, np.zeros((t - valid, *cands.shape[1:]), np.float32)])
            target = np.concatenate([target, np.zeros((t - valid, *target.shape[1:]), np.float32)])
        cand_mask = cands[..., 2] > 0
        if self.train and self.drop > 0:
            dropped = rng.random(cand_mask.shape) < self.drop
            cands[dropped] = 0.0
            cand_mask &= ~dropped
            cands[..., 2] = np.clip(cands[..., 2] * rng.uniform(0.7, 1.3, cand_mask.shape), 0, 1) \
                * cand_mask
        frame_mask = np.arange(t) < valid
        partial = np.zeros(t, bool)
        partial[:valid] = [r["partial"] for r in clip["rows"][start:end]]
        target[..., :3] = target[..., :3] * 2.0 - 1.0
        return {"cands": torch.from_numpy(cands), "cand_mask": torch.from_numpy(cand_mask),
                "target": torch.from_numpy(target), "frame_mask": torch.from_numpy(frame_mask),
                "partial": torch.from_numpy(partial),
                "clip": ci, "start": start}
