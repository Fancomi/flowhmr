"""Shuttle trajectory generation: whole badminton video -> multi-trajectory (x, y, visibility).

Adapted from FlowHMR's first stage (flow-matching MMDiT, video features -> motion latent).
Here the motion latent is replaced by K per-frame trajectory slots and the conditioning is a
per-frame DINOv3 ConvNeXt feature map (the encoder validated by the sport360_tracknetv5
``dinov3-convnext-encoder`` branch).

The trajectory is generated with rectified flow: x_t = (1 - t) * noise + t * target,
velocity v = target - noise, Euler integration from t=0 to t=1.
"""
__version__ = "0.1.0"
