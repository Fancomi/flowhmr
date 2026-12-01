"""The trained dinov3_sep3 detector split into a frozen feature extractor (v2 step 0).

``FrozenDetector(weights)`` builds the ORIGINAL graph (``model_runtime.make_model("dinov3_sep3")``
of the read-only dinov3 worktree), loads the checkpoint strictly and re-runs
``DINOv3Sep3TrackNet.forward`` step by step on the same submodules, so it can return the
intermediate maps as well as the final output:

  merged  {"skip1","skip2","skip3","bottleneck"}: 3-frame-merged skips, 64/128/256/512 ch at
          1/2, 1/4, 1/8, 1/16 of 288x512 (bottleneck = 18x32 = 576 positions per window)
  dec     [B, 64, 288, 512]  decoder map fed to the head (full input resolution)
  heatmap [B, 3, 288, 512]   sigmoid heatmaps of frames (prev, centre, next) -- exactly model(x)

``scripts/check_detector_split.py`` asserts ``heatmap`` is bit-identical to the original forward.

The detector stays in eval mode even under ``.train()``: the neck uses BatchNorm (running stats of
the released training), and batches of generator training mix clips.
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
DINOV3 = Path(__file__).resolve().parents[2] / "sport360_tracknetv5_dinov3"
RELEASED = DINOV3 / "weights/dinov3_round6_ep6.pt"
SKIP_NAMES = ("skip1", "skip2", "skip3", "bottleneck")


def load_original(weights=RELEASED, device="cpu"):
    """The untouched original model with ``weights`` loaded (strict)."""
    if str(DINOV3 / "scripts") not in sys.path:
        sys.path.insert(0, str(DINOV3 / "scripts"))
    from model_runtime import make_model
    weights = Path(weights)
    state = torch.load(weights, map_location=device, weights_only=weights.name == RELEASED.name)
    model = make_model("dinov3_sep3")
    model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device).eval()


class FrozenDetector(nn.Module):
    def __init__(self, weights=RELEASED, device="cpu"):
        super().__init__()
        self.net = load_original(weights, device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        net = self.net
        b, c, h, w = x.shape
        if c != 9:
            raise ValueError(f"expected 9 channels (3 RGB frames), got {c}")
        frames = (x.reshape(b * 3, 3, h, w) - net.mean) / net.std
        if net.input_scale != 1:
            frames = nn.functional.interpolate(frames, scale_factor=net.input_scale,
                                               mode="bilinear", align_corners=False)
        merged = []
        for feature, norm, merge in zip(net.encoder(frames), net.stage_norms, net.merge):
            feature = norm(feature)
            _, dim, fh, fw = feature.shape
            merged.append(merge(feature.reshape(b, 3 * dim, fh, fw)))
        merged = dict(zip(SKIP_NAMES, merged))
        dec = net.conv19(net.conv18(net.up4(net.neck(merged))))
        if dec.shape[-2:] != (h, w):
            raise ValueError(f"decoder output {tuple(dec.shape[-2:])} != input {(h, w)}")
        return {"merged": merged, "dec": dec, "heatmap": net.head(dec, None)}
