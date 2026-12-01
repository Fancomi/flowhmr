"""Evaluation on the sport360_tracknetv5 contract (``ball_level_v2``) without changing it.

The generator predicts whole-clip trajectories; the contract scores per-frame points matched to
every annotated ball within ``TOLERANCE_PX`` original pixels, counts pooled per data source,
score = mean over the three sources of (FDR + miss), lowest 选模分 selects the epoch and the test
splits are decoded only after the choice is locked.

This module rebuilds clip-level points exactly like ``scripts/fused_decode.py`` +
``scripts/evaluate.py`` of the dinov3 worktree: window start s, offset k -> clip frame s + k;
visible slots -> points on that frame (x, y in original pixels). The counting is then done by
that repository's own ``protocol`` module, imported read-only from the checked-out dinov3
worktree, so every number is the existing contract's number.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ClipWindows
from .flow import from_flow

TRACKNET_ROOT = Path(__file__).resolve().parents[2] / "sport360_tracknetv5_dinov3"
_TEST_SPLITS = ("base_test", "professional_test", "hard_val", "r6_test")
_ALL_SPLITS = ("base_val", "new_probe", "old_probe", "r6_val", "base_test",
               "professional_test", "hard_val", "r6_test")


def load_protocol(root=TRACKNET_ROOT):
    """Import ``scripts/protocol.py`` of the dinov3 worktree (read-only use of that repo)."""
    path = Path(root) / "scripts" / "protocol.py"
    spec = importlib.util.spec_from_file_location("sport360_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def decode_clip_points(model, dataset, steps=16, batch_size=4, device="cuda", seed=1234,
                       workers=8, progress=None):
    """{clip id: {frame: [(x, y), ...]}} of a whole decode of ``dataset``.

    Coordinates are in ``protocol.INPUT_HW`` space (288x512), the same space as the rows'
    ``balls`` -- *not* original pixels; ``rows["size"]`` carries the original resolution.
    """
    model.eval()
    h, w = dataset.hw
    generator = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=(device == "cuda"))
    frames_of = {}
    for number, batch in enumerate(loader, 1):
        frames = batch["frames"].to(device, non_blocking=True)
        # the whole-video trajectory: one deterministic forward for models with ``sample``
        # (no diffusion), the Euler rollout for the flow models
        steps = None if getattr(model, "deterministic", False) else steps
        x = model.sample(frames, steps=steps, generator=generator).float().cpu()
        px, py, visible = from_flow(x, slots=model.slots)
        px, py, visible = px.numpy() * w, py.numpy() * h, visible.numpy()
        # x/y readout: a model may implement ``localize`` (deterministic soft-argmax head at a
        # resolution the contract's 10 px needs); visibility always comes from the sampled
        # latent above, which is the generative (whole-trajectory) half of the model
        if hasattr(model, "localize"):
            loc = model.localize(frames).float().cpu().numpy()             # [B, T, K, 2]
            px, py = loc[..., 0] * w, loc[..., 1] * h
        for i in range(px.shape[0]):
            clip, start = batch["clip"][i], int(batch["start"][i])
            rows = frames_of.setdefault(clip, {})
            for k in range(px.shape[1]):
                pts = rows.setdefault(start + k, [])
                for slot in range(px.shape[2]):
                    if visible[i, k, slot]:
                        pts.append((float(px[i, k, slot]), float(py[i, k, slot])))
        if progress and (number % 10 == 0 or number == len(loader)):
            progress(f"decode {number}/{len(loader)}")
    return frames_of


def contract_rows(dataset, clip_points, max_balls):
    """Rows for ``protocol.rates``/``pool``: scored frames 1..N-2 of every clip in order.

    A frame contributes at most ``max_balls`` points. Which points survive is irrelevant to the
    one-to-one matching (it is distance-greedy and order-independent); they are sorted by
    (y, x) only so the row is deterministic.
    """
    rows = []
    for e in dataset.clips:
        per_frame = clip_points.get(e["id"], {})
        partial = set()
        for lo, hi in e.get("partial_ranges", ()):
            partial.update(range(lo, hi + 1))
        for frame in range(1, e["frames"] - 1):
            pts = sorted(per_frame.get(frame, []), key=lambda p: (p[1], p[0]))[:max_balls]
            rows.append({"size": [e["width"], e["height"]], "partial": frame in partial,
                         "points": [list(p) for p in pts], "balls": e["balls"][frame]})
    return rows


def split_counts(protocol, rows):
    """Counts of one split (identical loop to ``protocol.metrics``)."""
    counts = {}
    for r in rows:
        w, h = r["size"]
        sx, sy = w / protocol.INPUT_HW[1], h / protocol.INPUT_HW[0]
        protocol.match_frame(counts, [[x * sx, y * sy] for x, y in r["points"]],
                             [[x * sx, y * sy] for x, y in r["balls"]], r["partial"])
    return protocol.rates(counts)


def evaluate_split(protocol, model, manifest, cache, split, length, steps, device,
                   batch_size, workers, seed, progress=None):
    """One contract split: decode whole clips, rebuild frames, count.

    The manifest names the professional/round3 validation source ``probe`` and the contract
    splits it by ``domain`` into ``new_probe``/``old_probe``; ``protocol.scoring_view`` applies
    exactly that rename (the dinov3 trainer builds its validation sets the same way), so the
    split name of the contract -- not a raw manifest label -- selects the clips.
    """
    view = protocol.scoring_view(manifest, (split,))
    dataset = ClipWindows(view, cache, (split,), length=length, stride=length)
    points = decode_clip_points(model, dataset, steps=steps, device=device,
                                batch_size=batch_size, workers=workers, seed=seed,
                                progress=progress)
    return split_counts(protocol, contract_rows(dataset, points, protocol.MAX_BALLS))


def evaluate_model(protocol, model, manifest, cache, length, steps, device, batch_size=4,
                   workers=8, seed=1234, validation=True, test=False, progress=None):
    """{split: rates} for the validation splits and, only if ``test``, the locked test splits."""
    splits = (protocol.VALIDATION_SPLITS if validation else ()) + \
             (protocol.TEST_SPLITS if test else ())
    out = {}
    for split in splits:
        out[split] = evaluate_split(protocol, model, manifest, cache, split, length, steps,
                                    device, batch_size, workers, seed, progress)
    return out


def score(protocol, splits, sources):
    """protocol.summary of {split: rates}; ``sources`` is protocol.VALIDATION or protocol.TEST."""
    return protocol.summary(splits, sources)


def check_contract(protocol, root=TRACKNET_ROOT):
    """The imported contract must be the expected one, otherwise numbers are not comparable."""
    from pathlib import Path
    import hashlib
    text = (Path(root) / "scripts" / "protocol.py").read_bytes()
    if protocol.PROTOCOL != "ball_level_v2" or protocol.TOLERANCE_PX != 10.0 or \
            protocol.THRESHOLD != 0.30 or protocol.MAX_BALLS != 2:
        raise ValueError("the dinov3 worktree's protocol.py is not ball_level_v2 "
                         "(threshold 0.30, 10 px, 2 balls)")
    return {"protocol": protocol.PROTOCOL, "sha256": hashlib.sha256(text).hexdigest(),
            "source": str(Path(root) / "scripts" / "protocol.py")}


TEST_SPLITS = _TEST_SPLITS
ALL_SPLITS = _ALL_SPLITS
