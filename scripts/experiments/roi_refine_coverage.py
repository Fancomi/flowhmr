"""ROI refinement as a *refiner*: detector candidates, GT-centred crops, how much error is left.

The detector's points are the ROI centres its contract numbers are built from (``runs/rows``),
but they are 10-40 px off in original pixels. The ROI localiser needs the crop centred close to
the ball (<= half the crop) or the ball is out of view. This measures the two extremes honestly:

  * ``geometric``: crop centred on the *detector* point at ``crop`` input px; the ball is in view
    only when the detector error is under ``crop/2`` -- report coverage and the residual error of
    the refined points on exactly the crops where the ball is inside;
  * ``oracle``: crop centred on the annotation (upper bound of the refiner's accuracy).

Both are compared with the detector's own error on the same points. No detector change, no
contract change: the refined points are just the detector points moved by the ROI offset.

  python scripts/roi_refine_coverage.py --crop 48 --splits base_val --limit 2000
"""
import argparse
import json
import sys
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


def crops_from(manifest, cache, rows, crop, limit):
    """[(crop centred on detector point, detector point, gt point, geometry)] in input px."""
    by_clip = {}
    for e in manifest["clips"]:
        by_clip[e["id"]] = e
    out = []
    for row in rows:
        # ``decode_rows`` already returns points AND balls in the 288x512 input space (the
        # original pixels only appear through ``size``); rescaling here would put the ball at a
        # different place than its own detection -- an earlier version did that and reported
        # 175 px centre-to-label distances for points whose real error is ~1 px.
        balls = [[float(x), float(y)] for x, y in row["balls"]]
        if not balls:
            continue
        image = cv2.imread(f"{cache}/{row['clip']}/{row['frame']:06d}.png")
        if image is None:
            continue
        for point in row["points"]:
            gt = min(balls, key=lambda b: (b[0] - point[0]) ** 2 + (b[1] - point[1]) ** 2)
            for centre, kind in ((point, "geometric"), (gt, "oracle")):
                out.append((image, centre, gt, crop, kind))
                if len(out) >= limit:
                    return out
    return out


def roi(image, cx, cy, crop):
    x0, y0 = int(round(cx - crop / 2)), int(round(cy - crop / 2))
    h, w = image.shape[:2]
    pad = ((max(0, -y0), max(0, y0 + crop - h)),
           (max(0, -x0), max(0, x0 + crop - w)), (0, 0))
    padded = np.pad(image, pad, mode="edge")
    y0, x0 = y0 + pad[0][0], x0 + pad[1][0]
    patch = padded[y0:y0 + crop, x0:x0 + crop]
    return cv2.resize(patch, (P.INPUT_HW[1], P.INPUT_HW[0]), interpolation=cv2.INTER_LINEAR), x0, y0


def to_batch(items):
    """items: [(image, centre, gt, crop, kind), ...] -> (frames [B,3,H,W], crop origins)."""
    frames = np.stack([roi(im, cx, cy, c)[0] for im, (cx, cy), _gt, c, _k in items])
    origins = [roi_origin(cx, cy, c) for _im, (cx, cy), _gt, c, _k in items]
    return (torch.from_numpy(frames[:, :, :, ::-1].transpose(0, 3, 1, 2).copy()).float().cuda()
            / 255.0), origins


def roi_origin(cx, cy, crop):
    return int(round(cx - crop / 2)), int(round(cy - crop / 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", type=int, default=48)
    parser.add_argument("--splits", default="base_val,r6_val")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--minutes", type=float, default=6.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/roi_refine.json")
    args = parser.parse_args()
    manifest = json.loads((DINOV3 / "configs/dataset_shuttle4_round6.json").read_text())
    cache = DINOV3 / "cache/shuttle4_round6_frames"
    # 1) train the refiner on GT-centred crops of TRAINING splits only (it must find the ball,
    #    not learn a dataset offset)
    train = R.samples_from(manifest, cache, ("base_train", "hard_train"), args.crop, 4000, seed=1)
    val_in = R.samples_from(manifest, cache, ("base_val",), args.crop, 400, seed=2)
    model = R.RoiLocalizer().cuda()
    model.encoder.load_pretrained(str(R.PRETRAINED))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    starts = []
    def t_frames(f):
        return torch.from_numpy(np.stack([s[0] for s in f])).float().cuda() / 255.0
    def t_target(f):
        return torch.tensor([s[1] for s in f], dtype=torch.float32, device="cuda")
    t0 = __import__("time").monotonic()
    while __import__("time").monotonic() - t0 < args.minutes * 60:
        model.train()
        idx = np.random.default_rng(len(starts)).permutation(len(train))[:16]
        pred = model(t_frames([train[i] for i in idx]))
        loss = (pred - t_target([train[i] for i in idx])).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        starts.append(1)
    model.eval()

    # 2) refiner accuracy on held-out GT-centred crops (sanity of step 1)
    with torch.no_grad():
        pred = torch.cat([model(t_frames(val_in[i:i + 32])) for i in range(0, len(val_in), 32)])
        want = t_target(val_in)
        ref_err = float(((pred - want).abs() * (args.crop / 2.0) * 2.5).mean())
    print(json.dumps({"train_steps": len(starts), "gt_centred_refiner_err_px": round(ref_err, 2)}),
          flush=True)

    # 3) refiner on detector-centred crops: coverage (ball inside the crop) and residual error
    report = {}
    for split in args.splits.split(","):
        rows = json.loads((ROOT / f"runs/rows/{split}.json").read_text())
        items = crops_from(manifest, cache, rows, args.crop, args.limit)
        moved = []
        with torch.no_grad():
            for i in range(0, len(items), 32):
                chunk = items[i:i + 32]
                frames, origins = to_batch(chunk)
                pred = model(frames).cpu().numpy()
                for (image, centre, gt, crop, kind), (ox, oy), (px, py) in zip(
                        chunk, origins, pred):
                    x = ox + (px + 1) / 2 * crop
                    y = oy + (py + 1) / 2 * crop
                    inside = abs(gt[0] - centre[0]) <= crop / 2 and abs(gt[1] - centre[1]) <= crop / 2
                    moved.append({"kind": kind, "inside": inside,
                                  "det_err": float(np.hypot(*(np.subtract(centre, gt)))),
                                  "ref_err": float(np.hypot(x - gt[0], y - gt[1]))})
        for kind in ("geometric", "oracle"):
            sub = [m for m in moved if m["kind"] == kind]
            inside = [m for m in sub if m["inside"]]
            report[f"{split}/{kind}"] = {
                "crops": len(sub), "inside": len(inside),
                "coverage": round(len(inside) / max(1, len(sub)), 3),
                "det_err_px": round(float(np.mean([m["det_err"] for m in inside])) if inside else -1, 2),
                "ref_err_px": round(float(np.mean([m["ref_err"] for m in inside])) if inside else -1, 2)}
        print(json.dumps(report, indent=0), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
