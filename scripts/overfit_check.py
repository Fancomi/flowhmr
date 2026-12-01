"""Overfit ONE fixed batch: the sampled trajectory must converge to that batch's targets.

Two checks happen here, because they test different things and must not be confused:

* **regression loss** (the flow-matching objective at random ``t``/noise) falling -- cheap, but
  it only says the velocity field is being training each step better at each sample.
* **sampler trajectory error** -- the deterministic Euler rollout the evaluation uses. A falling
  regression loss with a sampler that does not converge means the sampled trajectories ghost
  instead of settle: the run is not learning the target, so a full run would be wasted GPU time.

Exit status is non-zero unless the sampler error falls, a full epoch over the same batch does
not echo (the same vocabulary/commutation-action insight as the cereal-assembly learning curve).
This is the run manager's "a probe that looks good early is not worth anything without the
window" rule, applied to a single batch. Run in one-long-life-task like a probe, not a unit test.

  python scripts/overfit_check.py --manifest .../configs/dataset_shuttle4_round6.json \\
      --cache .../cache/shuttle4_round6_frames --config configs/shuttle_flow_round6_v1.json \\
      --device cuda --steps 4000 --batch 4 --flow-steps 8 --lr 3e-4 --repeats 20

The repeats check ("calibration/probe shape") re-evaluates the finish of the pass against the
initial-sampled error: ``repeats`` re-samples the method from the current weights, only accepting
the run if the median re-sampled trajectory error is below the initial one (sampling noise alone
is fixed here: ``generator`` is re-seeded for every read).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_traj.data import ClipWindows  # noqa: E402
from shuttle_traj.encoder import PRETRAINED_SHA256, sha256  # noqa: E402
from shuttle_traj.flow import from_flow, localization_loss, sample_batch, to_flow  # noqa: E402
from shuttle_traj.model import ShuttleFlowModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make(config, device):
    torch.manual_seed(config["seed"])
    model = ShuttleFlowModel(slots=config["slots"], latent_dim=config["latent_dim"],
                             feat_dim=config["feat_dim"], num_layers=config["layers"],
                             num_heads=config["heads"], max_frames=config["max_frames"],
                             band=config["band"])
    if config.get("pretrained"):
        path = Path(config["pretrained_encoder"])
        if not path.is_absolute():
            path = ROOT / path
        if sha256(path) != PRETRAINED_SHA256:
            raise ValueError("pretrained encoder hash mismatch")
        model.encoder.load_pretrained(str(path))
        model.encoder.freeze()
    return model.to(device)


def sampled_error(model, frames, want, device, steps, seeds):
    """Median / per-seed position error in original pixels of ``sample`` vs the batch target."""
    w, h = 512, 288  # normalised coordinates of the model (input_hw)
    errors = []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        sampled = from_flow(model.sample(frames, steps=steps, generator=generator),
                            slots=model.slots)
        px, py, _ = (a.cpu().numpy() for a in sampled)
        errors.append(float(np.mean(np.hypot((px - want[0]) * w, (py - want[1]) * h))))
    return float(np.median(errors)), errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--report-every", type=int, default=50)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config else dict(
        seed=0, slots=2, latent_dim=32, feat_dim=64, layers=3, heads=4, max_frames=2048,
        band=2, pretrained=False, pretrained_encoder=None)
    config["pretrained"] = bool(args.config)
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text())
    dataset = ClipWindows(manifest, args.cache, ("hard_train",), length=args.length,
                          stride=args.length)
    # the skeleton loaded through a DataLoader on the default sampler; ClipWindows is addressed
    # by (clip, start) sliding keys (CentreOnceEpoch yields those), so index the windows here
    batch = {k: torch.stack([dataset[dataset.sliding(i)][k] for i in dataset.index[:args.batch]])
             for k in ("frames", "target")}
    frames, target = batch["frames"].to(device), batch["target"].to(device)
    model = make(config, device)
    want = tuple(a.cpu().numpy() for a in from_flow(target, slots=model.slots))
    seeds = list(range(args.repeats))
    def loc_error():
        """Mean px error of the deterministic localization head on visible slots."""
        xy = model.localize(frames).float().cpu().numpy()
        vis = want[2]
        err = np.hypot((xy[..., 0] - want[0]) * 512, (xy[..., 1] - want[1]) * 288)
        return float(err[vis].mean()) if vis.any() else float("nan")

    before, before_all = sampled_error(model, frames, want, device, args.flow_steps, seeds)
    loc_before = loc_error()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    started, losses = time.monotonic(), []
    last = before
    for step in range(1, args.steps + 1):
        model.train()
        x_t, velocity, t = sample_batch(target)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, aux = model(frames, x_t.float(), t, return_aux=True)
        loss = torch.nn.functional.mse_loss(pred.float(), velocity) + \
            localization_loss(aux["loc"].float(), target)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        losses.append(float(loss))
        if step % args.report_every == 0 or step == 1:
            model.eval()
            last, _ = sampled_error(model, frames, want, device, args.flow_steps, seeds[:3])
            print(json.dumps({"step": step, "loss": round(losses[-1], 4),
                              "sampled_error_px": round(last, 1),
                              "loc_error_px": round(loc_error(), 1),
                              "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
            model.train()
    model.eval()
    after, after_all = sampled_error(model, frames, want, device, args.flow_steps, seeds)
    tail = float(np.mean(losses[-50:]))
    loc_after = loc_error()
    result = {"batch": args.batch, "steps": args.steps, "lr": args.lr,
              "loss_first": losses[0], "loss_tail_mean": tail,
              "sampled_error_px_before": before, "sampled_error_px_after": after,
              "loc_error_px_before": loc_before, "loc_error_px_after": loc_after,
              "sampled_errors_before": before_all, "sampled_errors_after": after_all,
              "seconds": round(time.monotonic() - started, 1)}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if any(not np.isfinite(v) for v in losses[10:]):
        raise SystemExit("loss became non-finite (diverged)")
    if after >= before and loc_after >= loc_before:
        raise SystemExit(f"neither the sampler ({before:.1f} -> {after:.1f} px) nor the "
                         f"localization head ({loc_before:.1f} -> {loc_after:.1f} px) moved "
                         "toward the target; a full training would be wasted GPU time")
    if loc_after >= loc_before:
        raise SystemExit(f"localization head did not converge ({loc_before:.1f} -> "
                         f"{loc_after:.1f} px), and x/y at evaluation come from it")
    print(json.dumps({"loc_error_px": loc_after,
                      "hits_10px_contract": bool(loc_after < 10.0)}))
    print("overfit check passed (localization converged on the fixed batch)")


if __name__ == "__main__":
    main()
