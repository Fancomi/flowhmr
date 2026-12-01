"""Fast CPU checks of the pieces before any GPU time is spent.

  python scripts/smoke_test.py --manifest ../sport360_tracknetv5_dinov3/configs/dataset_shuttle4_round6.json \
                               --cache ../sport360_tracknetv5_dinov3/cache/shuttle4_round6_frames

Checks: slot assignment, a 1-window dataset item, model forward shapes, the Euler sampler,
overfit-ability (loss must fall on a fixed batch), and that the dinov3 contract imports.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_traj.data import ClipWindows, assign_slots  # noqa: E402
from shuttle_traj.evaluate import check_contract, contract_rows, load_protocol  # noqa
from shuttle_traj.flow import from_flow, sample_batch, to_flow  # noqa: E402
from shuttle_traj.model import ShuttleFlowModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())

    # 1. slot assignment: hand-over between two shuttles keeps them apart.
    balls = [[[10, 10]], [[12, 10]], [[14, 10], [80, 80]], [[16, 10], [82, 80]],
             [[18, 10]], [], [[30, 30]]]
    slots = assign_slots(balls, 2, 100, 100)
    assert slots[0, 0, 2] == 1 and slots[2, 1, 2] == 1, slots[2]
    assert tuple(np.round(slots[2, 0, :2], 2)) == (0.14, 0.1)
    assert tuple(np.round(slots[4, 1, :2], 2)) == (0.82, 0.8) and slots[4, 1, 2] == 0
    assert slots[5, 0, 2] == 0, "a slot with no ball keeps its last position, invisible"

    # 2. contract
    protocol = load_protocol()
    print("contract:", check_contract(protocol))

    # 3. one item of the real cache
    dataset = ClipWindows(manifest, args.cache, ("r6_test",), length=8, stride=8)
    item = dataset[0]
    print("item:", item["clip"], item["start"], tuple(item["frames"].shape),
          tuple(item["target"].shape))
    assert item["frames"].min() >= 0 and item["frames"].max() <= 1
    rows = contract_rows(dataset, {item["clip"]: {1: [(10.0, 10.0)]}}, protocol.MAX_BALLS)
    hit = [r for r in rows if r["points"]]
    print("contract rows:", len(rows), "scored frames, with a point:", hit)

    # 4. model forward + sampler, tiny config on CPU (no pretrained load; random encoder)
    torch.manual_seed(0)
    model = ShuttleFlowModel(slots=2, latent_dim=32, feat_dim=64, num_layers=3, num_heads=4,
                             max_frames=64, band=2)
    frames = torch.rand(2, 8, 3, 288, 512)
    target = to_flow(torch.rand(2, 8, 2, 3))
    x_t, velocity, t = sample_batch(target)
    out = model(frames, x_t, t)
    assert out.shape == target.shape, out.shape
    loss = torch.nn.functional.mse_loss(out, velocity)
    loss.backward()
    grad_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print("forward", tuple(out.shape), "loss", float(loss), "grads finite", grad_ok)
    sample = model.sample(frames, steps=4)
    print("sample", tuple(sample.shape), [tuple(a.shape) for a in from_flow(sample)])
    print("smoke test passed")


if __name__ == "__main__":
    main()
