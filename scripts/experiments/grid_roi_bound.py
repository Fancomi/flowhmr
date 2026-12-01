"""Feasibility bound of a grid-ROI whole-window detector: MISS rate under ORACLE centring.

The ROI experiments showed localisation inside a crop is learnable (0.6 px held out) while
whole-frame regression from the 1/8 map is not. The natural end-to-end detector is therefore a
grid of ROIs: each frame is covered by a fixed grid of crop-sized cells, and each cell says
"there is a shuttle here, at this offset". This script measures the *ceiling* of that design
with **oracle** placement -- crops are placed on the annotation and on uniform background, so the
only question is: can the localiser find a shuttle inside its crop and reject background, with
no centre-stage error at all?

If the miss rate here is already bad, the grid design is not worth a full pipeline. If it is
good, the remaining cost is coverage (how many cells it takes to always contain a shuttle),
which is a width/stride design choice.

  python scripts/grid_roi_bound.py --crop 48 --minutes 5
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
sys.path.insert(0, str(DINOV3 / "scripts"))     # protocol.py of the dinov3 worktree (read-only)
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import protocol as P  # noqa: E402
import roi_localization_probe as R  # noqa: E402

cv2.setNumThreads(1)


def crop_around(image, cx, cy, crop):
    x0, y0 = int(round(cx - crop / 2)), int(round(cy - crop / 2))
    h, w = image.shape[:2]
    pad = ((max(0, -y0), max(0, y0 + crop - h)), (max(0, -x0), max(0, x0 + crop - w)), (0, 0))
    padded = np.pad(image, pad, mode="edge")
    y0, x0 = y0 + pad[0][0], x0 + pad[1][0]
    return cv2.resize(padded[y0:y0 + crop, x0:x0 + crop], (P.INPUT_HW[1], P.INPUT_HW[0]),
                      interpolation=cv2.INTER_LINEAR), int(round(cx - crop / 2)), int(round(cy - crop / 2))


def frame_samples(manifest, cache, splits, crop, limit, seed):
    """[(crop, (offset x, y) in [-1,1], is_positive)]: one positive per frame, one background."""
    rng = np.random.default_rng(seed)
    clips = [e for e in manifest["clips"] if e["split"] in splits]
    rng.shuffle(clips)
    out = []
    for e in clips:
        for frame in range(1, e["frames"] - 1):
            if len(out) >= limit:
                return out
            image = cv2.imread(f"{cache}/{e['id']}/{frame:06d}.png")
            if image is None:
                continue
            balls = [[x * P.INPUT_HW[1] / e["width"], y * P.INPUT_HW[0] / e["height"]]
                     for x, y in e["balls"][frame]]
            for x, y in balls:
                patch, ox, oy = crop_around(image, x, y, crop)
                out.append((patch, ((x - ox) / crop * 2 - 1, (y - oy) / crop * 2 - 1), True))
            # a uniform background cell, kept >= crop/2 away from every annotated shuttle
            for _ in range(10):
                x, y = rng.uniform(crop, P.INPUT_HW[1] - crop), rng.uniform(crop, P.INPUT_HW[0] - crop)
                if all(np.hypot(x - b[0], y - b[1]) > crop * 0.75 for b in balls):
                    patch, ox, oy = crop_around(image, x, y, crop)
                    out.append((patch, ((x - ox) / crop * 2 - 1, (y - oy) / crop * 2 - 1), False))
                    break
    return out


def blobs(xy, hw, radius):
    """[B, 2] offsets in [-1, 1] -> [B, h, w] Gaussians (row-major, same grid as the decoder)."""
    h, w = hw
    ys = (torch.arange(h, device=xy.device) + 0.5) / h
    xs = (torch.arange(w, device=xy.device) + 0.5) / w
    cx, cy = ((xy[:, 0] + 1) / 2).view(-1, 1, 1), ((xy[:, 1] + 1) / 2).view(-1, 1, 1)
    d2 = (xs.view(1, 1, -1) - cx) ** 2 * (w / h) ** 2 + (ys.view(1, -1, 1) - cy) ** 2
    return torch.exp(-d2 / (2 * (radius / h) ** 2))


def to_batch(items):
    x = torch.from_numpy(np.stack([s[0][:, :, ::-1].transpose(2, 0, 1) for s in items]).copy())
    xy = torch.tensor([s[1] for s in items], dtype=torch.float32)
    positive = torch.tensor([s[2] for s in items], dtype=torch.bool)
    return x.cuda().float() / 255.0, xy.cuda(), positive.cuda()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", type=int, default=48)
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--thresholds", default="0.3,0.5,0.7")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/grid_roi_bound.json")
    args = parser.parse_args()
    manifest = json.loads((DINOV3 / "configs/dataset_shuttle4_round6.json").read_text())
    cache = DINOV3 / "cache/shuttle4_round6_frames"
    train = frame_samples(manifest, cache, ("base_train", "hard_train"), args.crop, 5000, 1)
    val = frame_samples(manifest, cache, ("base_val",), args.crop, 600, 2)
    print(json.dumps({"train_crops": len(train), "val_crops": len(val),
                      "train_positive": sum(1 for s in train if s[2]),
                      "val_positive": sum(1 for s in val if s[2])}), flush=True)
    model = R.RoiLocalizer().cuda()
    model.encoder.load_pretrained(str(R.PRETRAINED))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    started, step = time.monotonic(), 0
    while time.monotonic() - started < args.minutes * 60:
        model.train()
        idx = np.random.default_rng(step).permutation(len(train))[:16]
        x, xy, positive = to_batch([train[i] for i in idx])
        logits = model.raw_logits(x)              # [B, 2, h, w]
        slot = logits[:, 0:1]                     # [B, 1, h, w]
        heat = blobs(xy, slot.shape[-2:], radius=1.0)          # [B, h, w]
        pos = positive.view(-1, 1, 1, 1)
        target = pos.float() * heat.unsqueeze(1)               # blob on positive, zero on bg
        loss = torch.nn.functional.binary_cross_entropy_with_logits(slot, target)
        loss = loss * 1.0
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    model.eval()
    report = {"steps": step, "crop": args.crop}
    with torch.no_grad():
        preds = {"xy": [], "peak": [], "positive": []}
        for i in range(0, len(val), 32):
            chunk = val[i:i + 32]
            x, xy, positive = to_batch(chunk)
            logits = model.raw_logits(x)
            preds["xy"].append(model.offset(logits).cpu())
            preds["peak"].append(torch.sigmoid(logits[:, 0]).amax((-2, -1)).cpu())
            preds["positive"].append(positive.cpu())
        xy = torch.cat(preds["xy"]); peak = torch.cat(preds["peak"])
        positive = torch.cat(preds["positive"])
        want_xy = torch.tensor([s[1] for s in val], dtype=torch.float32)
        err = ((xy - want_xy).abs() * (args.crop / 2.0) * 2.5).mean(-1)   # original px
        for t in [float(v) for v in args.thresholds.split(",")]:
            detected = peak > t
            miss = float((~detected & positive).sum()) / max(1, int(positive.sum()))
            fp = float((detected & ~positive).sum()) / max(1, int((~positive).sum()))
            ok = detected & positive & (err < 10.0)
            report[f"t={t}"] = {"miss_rate": round(miss, 4), "background_fp_rate": round(fp, 4),
                                "hit_rate_10px": round(float(ok.sum()) / max(1, int(positive.sum())), 4),
                                "mean_err_px": round(float(err[(detected & positive)].mean()) if (detected & positive).any() else -1, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
