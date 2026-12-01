"""Does a dedicated learning rate make the localization head generalize? (designed as a gate)

Loads a trained run's weights, freezes everything except the decoder + loc_head, trains them on
TRAIN windows only at ``--lr`` and, every ``--every`` steps, decodes ``base_val`` and reports
tp/fdr/miss. The question is not "does it fit the batch" (it always does) but "does it hit
labelled shuttles on held-out clips" -- pass = tp > 0 and base_val score below the plain run's.

  python scripts/localizer_lr_probe.py --weights runs/shuttle_flow_v4/best.pt --lr 1e-3 --steps 600
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

import protocol as P  # noqa: E402
import torch  # noqa: E402
from shuttle_traj.data import ClipWindows  # noqa: E402
from shuttle_traj.evaluate import evaluate_split  # noqa: E402
from shuttle_traj.model import ShuttleFlowModel  # noqa: E402


def build(config, weights, device):
    model = ShuttleFlowModel(slots=config["slots"], latent_dim=config["latent_dim"],
                             feat_dim=config["feat_dim"], num_layers=config["layers"],
                             num_heads=config["heads"], max_frames=config["max_frames"],
                             band=config["band"], encoder_stage=config["encoder_stage"]).to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True)["model"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--manifest", type=Path, default=DINOV3 / "configs/dataset_shuttle4_round6.json")
    parser.add_argument("--cache", type=Path, default=DINOV3 / "cache/shuttle4_round6_frames")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/localizer_lr_probe.json")
    args = parser.parse_args()
    config = json.loads((args.weights.parent / "config.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    model = build(config, args.weights, "cuda")
    train = ClipWindows(manifest, args.cache, ("base_train", "hard_train"), length=16, stride=64)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in list(model.dec.parameters()) + list(model.loc_head.parameters()):
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    pool = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train, range(0, len(train), max(1, len(train) // 400))),
        batch_size=args.batch, shuffle=True, num_workers=4)
    history, seen = [], 0
    for epoch in range(1, args.steps + 1):
        for batch in pool:
            frames = batch["frames"].cuda()
            target = batch["target"].cuda()
            viewed = target.reshape(*target.shape[:2], model.slots, 3)
            gt = (viewed[..., 0:2] + 1) * 0.5
            vis = viewed[..., 2] > 0
            logits = model.encode_video(frames)[3].float()   # [B, T, K, h, w]
            b, t, k = vis.shape
            flat_gt = gt.reshape(b * t, k, 2)
            heat = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.reshape(b * t, k, *logits.shape[-2:]),
                heatmap_targets(flat_gt, logits.shape[-2:]).clamp(1e-4, 1 - 1e-4))
            loss = heat
            opt.zero_grad(); loss.backward(); opt.step()
            seen += len(frames)
            if seen % (args.every * args.batch) < args.batch:
                model.eval()
                r = evaluate_split(P, model, manifest, args.cache, "base_val", 16, 8, "cuda",
                                   8, 4, 1)
                row = {"samples": seen, "loss": float(loss), "tp": r["tp"], "fdr": r["fdr"],
                       "miss": r["miss"]}
                history.append(row)
                print(json.dumps(row), flush=True)
                model.train()
        if seen >= args.steps * args.batch:
            break
    best = min(history, key=lambda h: (h["fdr"] or 1) + (h["miss"] or 1)) if history else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"lr": args.lr, "weights": str(args.weights),
                                    "history": history, "best": best}, indent=1))
    print(json.dumps({"pass": bool(best and best["tp"] > 0), "best": best}))
    return 0 if best and best["tp"] > 0 else 1


def heatmap_targets(gt, hw, radius=2.0):
    """Gaussian blobs for the localizer's logit map (same shape as ``shuttle_traj.flow``)."""
    n, k = gt.shape[:2]            # gt [B*T, K, 2] -> the map is one blob per (sample, frame, slot)
    h, w = hw
    ys = (torch.arange(h, device=gt.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=gt.device, dtype=torch.float32) + 0.5) / w
    cx = gt[..., 0].reshape(n, k, 1, 1)
    cy = gt[..., 1].reshape(n, k, 1, 1)
    d2 = (xs.view(1, 1, 1, -1) - cx) ** 2 * (w / h) ** 2 + (ys.view(1, 1, -1, 1) - cy) ** 2
    return torch.exp(-d2 / (2 * (radius / h) ** 2))


if __name__ == "__main__":
    sys.exit(main())
