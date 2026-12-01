"""v2: FlowHMR-style generative whole-clip shuttle trajectories.

The frozen dinov3_sep3 detector (``shuttle_traj.detector``) supplies per-frame spatial tokens:
the top-N peaks of its fused heatmap with the decoder feature at each peak. A FlowHMR MM-DiT
(``flowhmr.network`` double/single stream blocks, rectified flow, x1 prediction, logit-normal t,
Euler sampling) generates K trajectory slots (x, y, visibility) per frame from noise,
conditioned on those tokens over the whole window.
"""
