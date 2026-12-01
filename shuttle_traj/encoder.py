"""DINOv3 ConvNeXt-tiny encoder stages, copied verbatim (operators and parameter names) from
``sport360_tracknetv5_dinov3/scripts/dinov3_tracknet.py`` so the pretrained ModelScope
safetensors load with strict key matching.

Only the four stages are kept: this project uses the per-frame feature maps, not the
TrackNetV2 neck / R-STR head. The weights are frozen by default (see ``freeze``).
"""
import hashlib
from pathlib import Path

import torch
import torch.nn as nn

DEPTHS, DIMS = (3, 3, 9, 3), (96, 192, 384, 768)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EPS = 1e-6
PRETRAINED_SHA256 = "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels of an NCHW tensor (DINOv3 'channels_first')."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.layer_norm = nn.LayerNorm(dim, eps=EPS)
        self.pointwise_conv1 = nn.Linear(dim, 4 * dim)
        self.activation_fn = nn.GELU()
        self.pointwise_conv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        y = self.depthwise_conv(x).permute(0, 2, 3, 1)
        y = self.pointwise_conv2(self.activation_fn(self.pointwise_conv1(self.layer_norm(y))))
        return x + (y * self.gamma).permute(0, 3, 1, 2)


class Stage(nn.Module):
    def __init__(self, index):
        super().__init__()
        out = DIMS[index]
        if index == 0:
            self.downsample_layers = nn.ModuleList([nn.Conv2d(3, out, 4, stride=4),
                                                    LayerNorm2d(out, eps=EPS)])
        else:
            self.downsample_layers = nn.ModuleList([LayerNorm2d(DIMS[index - 1], eps=EPS),
                                                    nn.Conv2d(DIMS[index - 1], out, 2, stride=2)])
        self.layers = nn.ModuleList(Block(out) for _ in range(DEPTHS[index]))

    def forward(self, x):
        for layer in self.downsample_layers:
            x = layer(x)
        for layer in self.layers:
            x = layer(x)
        return x


class DINOv3ConvNeXtTiny(nn.Module):
    """Encoder stages only; returns the four stage outputs (no final pooled norm)."""

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(Stage(i) for i in range(4))

    def forward(self, x):
        out = []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out

    def load_pretrained(self, path, check_sha256=True):
        from safetensors.torch import load_file
        if check_sha256 and sha256(Path(path)) != PRETRAINED_SHA256:
            raise ValueError(f"DINOv3 weights hash mismatch: {path}")
        state = {k: v for k, v in load_file(str(path)).items() if k.startswith("stages.")}
        self.load_state_dict(state, strict=True)  # every encoder tensor must come from the file
        return len(state)

    def freeze(self):
        for p in self.parameters():
            p.requires_grad_(False)
        return self


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
