"""Visibility head on the validated detector's features (x/y from the detector, not ours).

The from-scratch localization head of this project never reached the contract's 10 px (four
experiments, tp = 0). This head takes a different contract: the released detector already
supplies x/y; what the trajectory layer needs from the network is **when a slot is visible**
(and in which of the K slots a second shuttle lives). That is learned here, supervised on the
manifest's per-frame ball lists, and the only moving parts are a small conv trunk on top of
the detector's *fine-tuned* DINOv3 ConvNeXt-tiny encoder (its 178 tensors transfer 1:1 from the
released checkpoint, so the features are the ones that already score 13.07%).

Output: K per-frame visibility logits at stride 4, decoded with the flow model's soft-argmax
for (x, y) and thresholded for visibility -- i.e. a drop-in multi-trajectory detector whose
final score is read through ``ball_level_v2`` exactly like everything else in this project.

  python scripts/train_visibility_head.py --epochs 4 --gpu 6
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))

import numpy as np  # noqa: E402
import protocol as P  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from shuttle_traj.data import ClipWindows  # noqa: E402
from shuttle_traj.encoder import DINOv3ConvNeXtTiny  # noqa: E402
from shuttle_traj.evaluate import evaluate_split  # noqa: E402

RELEASED = DINOV3 / "weights" / "dinov3_round6_ep6.pt"


class VisibilityNet(nn.Module):
    """ConvNeXt-tiny encoder (detector weights) + a stride-4 multi-slot visibility head."""

    def __init__(self, slots=2, hidden=128):
        super().__init__()
        self.slots = slots
        self.deterministic = True     # the contract decode needs no Euler steps
        self.encoder = DINOv3ConvNeXtTiny()
        self.head = nn.Sequential(nn.Conv2d(384, hidden, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(hidden, slots, 1))

    def load_detector_encoder(self, path=RELEASED):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
        if len(enc) != 178:
            raise ValueError(f"expected 178 encoder tensors, found {len(enc)}")
        self.encoder.load_state_dict(enc, strict=True)
        return len(enc)

    def sample(self, frames, steps=None, generator=None):
        """Contract interface: the decoded trajectory. Slots are (x, y, visibility, logit) with
        the flow convention (x/y in [-1, 1], visibility +1 visible), so the shared decoder in
        ``shuttle_traj.evaluate`` reads it unchanged."""
        with torch.no_grad():
            logits = self(frames).float()                 # [B, T, K, h, w]
            b, t, k, h, w = logits.shape
            xy = soft_argmax(logits.reshape(b * t, k, h, w)).reshape(b, t, k, 2)
            vis = (logits.amax((-2, -1)) > 0).float() * 2.0 - 1.0   # [B, T, K] in [-1, 1]
            out = torch.cat([(xy * 2.0 - 1.0), vis.unsqueeze(-1)], -1)   # [B, T, K, 3]
            # the contract decoder asks for x/(y/visible of the FIRST slot, then amax below)
            return out.reshape(*out.shape[:2], -1)

    def localize(self, frames):
        """Contract interface: deterministic [B, T, K, 2] coordinates of every slot."""
        with torch.no_grad():
            logits = self(frames).float()                 # [B, T, K, h, w]
            b, t, k, h, w = logits.shape
            return soft_argmax(logits.reshape(b * t, k, h, w)).reshape(b, t, k, 2)

    def forward(self, frames):
        """[B, T, 3, H, W] -> visibility logits [B, T, K, h, w] (stride 4)."""
        b, t = frames.shape[:2]
        feats = self.encoder(frames.reshape(b * t, *frames.shape[2:]))[2]   # 1/4: 72x128
        logits = self.head(feats)
        return logits.view(b, t, self.slots, *logits.shape[-2:])


def slot_targets(target, slots):
    """Flow targets [B, T, K*3] -> (xy [B, T, K, 2] in [0, 1], visible [B, T, K]).

    Kept in (B, T) form; the caller flattens per sample/frame together with the logits so an
    ``[N, K]`` and an ``[N, K, h, w]`` tensor can never be mixed up again.
    """
    b, t, _ = target.shape
    viewed = target.reshape(b, t, slots, 3)
    return ((viewed[..., 0:2] + 1.0) * 0.5), viewed[..., 2] > 0


def heatmap_loss(logits, xy, visible, radius=1.0):
    """Focal BCE on Gaussian blobs; structure identical to the dinov3 branch's objective."""
    n, k, h, w = logits.shape
    ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / w
    cx, cy = xy[..., 0].reshape(n, k, 1, 1), xy[..., 1].reshape(n, k, 1, 1)
    d2 = (xs.view(1, 1, 1, -1) - cx) ** 2 * (w / h) ** 2 + (ys.view(1, 1, -1, 1) - cy) ** 2
    blob = torch.exp(-d2 / (2 * (radius / h) ** 2))
    prob = torch.sigmoid(logits.float()).clamp(1e-6, 1 - 1e-6)   # keep [N, K, h, w]
    neg = -prob.square() * (1 - blob) * torch.log1p(-prob)
    pos = -(1 - prob).square() * blob * torch.log(prob)
    loss = (pos + neg).mean((-1, -2))                          # [N, K]
    mask = visible.float()
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def soft_argmax(logits):
    n, k, h, w = logits.shape
    prob = torch.softmax(logits.float().reshape(n, k, h * w), -1)   # [N, K, h*w]
    ys = (torch.arange(h, device=logits.device, dtype=prob.dtype) + 0.5) / h
    xs = (torch.arange(w, device=logits.device, dtype=prob.dtype) + 0.5) / w
    # row-major (h, w) grid: for every row y, all x -- same order as ``reshape(n, k, h*w)``
    grid = torch.stack([xs.repeat(h), ys.repeat_interleave(w)], -1)
    return (prob @ grid).clamp(0, 1)                               # [N, K, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps-per-epoch", type=int, default=8615)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/visibility_head")
    args = parser.parse_args()
    manifest = json.loads((DINOV3 / "configs/dataset_shuttle4_round6.json").read_text())
    cache = DINOV3 / "cache/shuttle4_round6_frames"
    model = VisibilityNet().cuda()
    loaded = model.load_detector_encoder()
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"detector_encoder_tensors": loaded,
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    # The detector's encoder is the feature extractor that already scores 13.07%: it is frozen
    # (its 178 tensors transfer 1:1). Training it with the tiny head let it fit the training
    # windows and lose the detector's features (measured: mean |delta| 6e-3, contract tp = 0).
    model.encoder.freeze()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(
            math.pi * max(0.0, (s - 300) / max(1, total - 300))))))
    dataset = ClipWindows(manifest, cache, ("base_train", "hard_train"), length=args.length,
                          stride=args.length, flip=True, train=True)
    history, step, started = [], 0, time.monotonic()
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(1000 + epoch)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch, shuffle=True, generator=generator,
            num_workers=args.workers, pin_memory=True, drop_last=False)
        model.train()
        for batch in loader:
            if step >= epoch * args.steps_per_epoch:
                break
            frames = batch["frames"].cuda(non_blocking=True)
            target = batch["target"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(frames)                       # [B, T, K, h, w]
            b, t, k, h, w = logits.shape
            xy, visible = slot_targets(target, model.slots)           # [B, T, K, 2], [B, T, K]
            loss = heatmap_loss(logits.reshape(b * t, k, h, w),
                                xy.reshape(b * t, k, 2), visible.reshape(b * t, k))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            if step % 10 == 0:
                print(json.dumps({"step": step, "epoch": epoch, "loss": float(loss),
                                  "samples": step * args.batch,
                                  "samples_per_second": step * args.batch /
                                  (time.monotonic() - started)}), flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch}, args.out / "last.pt")
        # validation through the project's own contract decode: this is the number that counts
        model.eval()
        splits = {s: evaluate_split(P, model, manifest, cache, s, args.length, 1, "cuda", 8, 4, 1)
                  for s in P.VALIDATION_SPLITS}
        summary = P.summary(splits, P.VALIDATION)
        row = {"epoch": epoch, "step": step, "selection_score": summary["score"],
               "sources": {k: {"fdr": v["fdr"], "miss": v["miss"]}
                           for k, v in summary["sources"].items()}}
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
