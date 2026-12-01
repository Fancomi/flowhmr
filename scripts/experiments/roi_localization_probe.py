"""Is sub-pixel shuttle localization learnable from DINOv3 features when the ROI is big?

The whole-frame runs failed with a decisive signature (train 34 -> 17 px, val 24 -> 47 px): the
model memorises training windows and does not generalise. This experiment removes the two most
likely causes at once -- coarse readout and tiny objects -- by cropping a ``crop``-pixel box of
the 288x512 frame around the annotated ball, upsampling it to 288x512, and regressing the offset
inside the crop. Each crop is a separate sample, so generalisation on *training* clips (never on
val clips) can be measured directly.

Pass = held-out clips reach < 10 px original-equivalent error (the contract tolerance).
Exit code 0 = pass, 1 = fail. Bounded to ``--minutes`` wall time.

  python scripts/roi_localization_probe.py --crop 48 --minutes 10 --lr 3e-4
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from shuttle_traj.encoder import DINOv3ConvNeXtTiny  # noqa: E402

cv2.setNumThreads(1)
H, W = 288, 512
PRETRAINED = DINOV3 / "pretrained/dinov3-convnext-tiny-pretrain-lvd1689m/model.safetensors"


class RoiLocalizer(nn.Module):
    """DINOv3 ConvNeXt-tiny (ImageNet normalisation) -> stride-8 2-slot head (slot 0 = ball)."""

    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = DINOv3ConvNeXtTiny()
        self.head = nn.Sequential(nn.Conv2d(192, hidden, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(hidden, 2, 1))
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
                             persistent=False)

    def raw_logits(self, crops):
        """[B, K=2, h, w] head logits on the stride-8 map (slot 0 = the shuttle)."""
        x = (crops - self.mean) / self.std
        return self.head(self.encoder(x)[1]).float()

    def offset(self, logits):
        """[B, K, h, w] -> [B, 2] (x, y) offset of slot 0 inside the crop, in [-1, 1]."""
        prob = torch.softmax(logits[:, 0].reshape(len(logits), -1), -1)   # [B, h*w]
        h, w = logits.shape[-2:]
        ys = (torch.arange(h, device=logits.device) + 0.5) / h
        xs = (torch.arange(w, device=logits.device) + 0.5) / w
        grid = torch.stack([xs.repeat(h), ys.repeat_interleave(w)], -1)   # row-major
        return (prob @ grid) * 2.0 - 1.0                                  # [B, 2]

    def forward(self, crops):
        logits = self.raw_logits(crops)
        prob = torch.softmax(logits[:, 0].reshape(len(crops), -1), -1)
        h, w = logits.shape[-2:]
        ys = (torch.arange(h, device=crops.device) + 0.5) / h
        xs = (torch.arange(w, device=crops.device) + 0.5) / w
        grid = torch.stack([xs.repeat(h), ys.repeat_interleave(w)], -1)
        return (prob @ grid) * 2.0 - 1.0                     # [B, 2] slot-0 offset


def samples_from(manifest, cache, splits, crop, limit, seed=0):
    """[(crop uint8 CHW, offset xy in [-1,1], scale px)] from annotated frames of ``splits``."""
    rng = np.random.default_rng(seed)
    clips = [e for e in manifest["clips"] if e["split"] in splits]
    rng.shuffle(clips)
    out = []
    for e in clips:
        for frame in range(1, e["frames"] - 1):
            if len(out) >= limit:
                return out
            balls = e["balls"][frame]
            if not balls:
                continue
            x, y = balls[int(rng.integers(len(balls)))]
            cx, cy = x * W / e["width"], y * H / e["height"]
            half = crop / 2.0
            x0, y0 = int(round(cx - half)), int(round(cy - half))
            image = cv2.imread(f"{cache}/{e['id']}/{frame:06d}.png")
            if image is None:
                continue
            pad = ((max(0, -y0), max(0, y0 + crop - H)), (max(0, -x0), max(0, x0 + crop - W)), (0, 0))
            padded = np.pad(image, pad, mode="edge")[y0 + pad[0][0]:y0 + pad[0][0] + crop,
                                                      x0 + pad[1][0]:x0 + pad[1][0] + crop]
            roi = cv2.resize(padded, (W, H), interpolation=cv2.INTER_LINEAR)
            offset = ((cx - x0) / crop * 2 - 1, (cy - y0) / crop * 2 - 1)
            out.append((roi[:, :, ::-1].transpose(2, 0, 1).copy(), offset, e["width"] / W))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", type=int, default=48)
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--val-samples", type=int, default=400)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/roi_probe.json")
    args = parser.parse_args()
    manifest = json.loads((DINOV3 / "configs/dataset_shuttle4_round6.json").read_text())
    cache = DINOV3 / "cache/shuttle4_round6_frames"
    # held out: the probe never trains on base_val; it measures generalisation to unseen clips
    train = samples_from(manifest, cache, ("base_train", "hard_train"), args.crop,
                         args.train_samples, seed=1)
    val = samples_from(manifest, cache, ("base_val",), args.crop, args.val_samples, seed=2)
    print(json.dumps({"train_crops": len(train), "val_crops": len(val), "crop": args.crop}),
          flush=True)
    model = RoiLocalizer().cuda()
    model.encoder.load_pretrained(str(PRETRAINED))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    t_frames = lambda f: torch.from_numpy(np.stack([s[0] for s in f])).float().cuda() / 255.0
    t_target = lambda f: torch.tensor([s[1] for s in f], dtype=torch.float32, device="cuda")
    ox = lambda f: torch.tensor([s[2] for s in f], dtype=torch.float32, device="cuda")

    def evaluate(batches):
        model.eval(); errors = []
        with torch.no_grad():
            for chunk in batches:
                pred = model(t_frames(chunk))
                want = t_target(chunk)
                # offset error -> original pixels: crop_size/2 input px per unit offset x2.5
                err = ((pred - want).abs() * (args.crop / 2.0) * ox(chunk).unsqueeze(-1))
                errors.append(err.reshape(-1))
        model.train()
        return float(torch.cat(errors).mean())

    val_batches = [val[i:i + 64] for i in range(0, len(val), 64)]
    train_batches = [train[i:i + 64] for i in range(0, len(train), 64)]
    started, step, history = time.monotonic(), 0, []
    print(json.dumps({"start_val_error_px": round(evaluate(val_batches), 1),
                      "start_train_error_px": round(evaluate(train_batches), 1)}), flush=True)
    idx = np.arange(len(train))
    while time.monotonic() - started < args.minutes * 60:
        np.random.default_rng(step).shuffle(idx)
        for i in range(0, len(idx) - args.batch + 1, args.batch):
            if time.monotonic() - started > args.minutes * 60:
                break
            chunk = [train[j] for j in idx[i:i + args.batch]]
            model.train()
            pred = model(t_frames(chunk))
            loss = (pred - t_target(chunk)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        row = {"step": step, "minutes": round((time.monotonic() - started) / 60, 2),
               "train_error_px": round(evaluate(train_batches), 1),
               "val_error_px": round(evaluate(val_batches), 1)}
        history.append(row)
        print(json.dumps(row), flush=True)
    best = min(history, key=lambda r: r["val_error_px"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"crop": args.crop, "lr": args.lr, "history": history,
                                    "best": best}, indent=1))
    passed = best["val_error_px"] < 10.0
    print(json.dumps({"pass": passed, "best": best}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
