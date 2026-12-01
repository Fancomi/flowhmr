"""Per-frame candidate tokens from the frozen detector, plus the contract rows of the same pass.

For every scored frame f (centres 1..N-2, the contract's frames) the fused heatmap is the
contract's: mean of [window f map 1, window f-1 map 2, window f+1 map 0]. From it we keep

  * ``points``: the contract decode (threshold, contours) -> identical to ``runs/rows``;
  * ``cands`` [N_CAND, 3 + 64]: up to N_CAND local maxima (NMS 7x7, heat >= MIN_HEAT), highest
    first, as (x, y in 288x512 input px, peak heat) + the 64-d decoder map of window f at the
    peak. Sub-pixel x, y = centroid of the 7x7 neighbourhood weighted by (heat - peak/2)+, in pixel
    indices like the contour centroid the contract uses. Empty slots are all-zero (heat 0 = padding).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

N_CAND, MIN_HEAT, NMS = 8, 0.02, 7
FEAT = 64


def peaks(heat, n=N_CAND, min_heat=MIN_HEAT, nms=NMS):
    """heat [H, W] (GPU) -> [n, 3] (x, y, heat), zero rows for missing peaks."""
    h, w = heat.shape
    pooled = F.max_pool2d(heat[None, None], nms, stride=1, padding=nms // 2)[0, 0]
    keep = (heat == pooled) & (heat >= min_heat)
    score = torch.where(keep, heat, torch.zeros_like(heat)).flatten()
    val, idx = score.topk(n)
    r = nms // 2
    padded = F.pad(heat, (r, r, r, r))
    offs = torch.arange(-r, r + 1, device=heat.device)
    y, x = idx // w, idx % w
    patch = padded[(y[:, None, None] + r + offs[None, :, None]),
                   (x[:, None, None] + r + offs[None, None, :])]          # [n, nms, nms]
    wgt = (patch - val[:, None, None] / 2).clamp_min(0)
    s = wgt.sum((1, 2)).clamp_min(1e-12)
    offs = offs.float()
    cx = x + (wgt.sum(1) * offs).sum(1) / s       # pixel-index convention (= contour centroid)
    cy = y + (wgt.sum(2) * offs).sum(1) / s
    out = torch.stack([cx, cy, val], 1)
    return out * (val > 0)[:, None]


def sample_feat(dec, xy):
    """dec [C, H, W], xy [n, 2] pixel indices -> [n, C] bilinear at the points."""
    c, h, w = dec.shape
    grid = torch.stack([(xy[:, 0] + 0.5) / w * 2 - 1, (xy[:, 1] + 0.5) / h * 2 - 1], -1)
    grid = grid.view(1, 1, -1, 2)
    return F.grid_sample(dec[None].float(), grid, align_corners=False)[0, :, 0].T


@torch.inference_mode()
def extract(detector, dataset, threshold, max_balls, workers=8, batch=8):
    """-> list of rows {"clip","frame","size","balls","partial","points","cands"} (contract order)."""
    from fused_decode import contract_backend
    from model_runtime import points
    device = next(detector.parameters()).device
    detector.eval().to(memory_format=torch.channels_last)
    size = {e["id"]: [e["width"], e["height"]] for e in dataset.clips}
    loader = DataLoader(dataset, batch_size=batch, num_workers=workers, shuffle=False,
                        pin_memory=True)
    rows, pending, current = [], {}, None

    def finish(f):
        rec = pending[f]
        maps = [rec["maps"][1]]
        if f - 1 in pending:
            maps.append(pending[f - 1]["maps"][2])
        if f + 1 in pending:
            maps.append(pending[f + 1]["maps"][0])
        fused = torch.stack(maps).mean(0)
        cand = peaks(fused)
        feat = sample_feat(rec["dec"], cand[:, :2]) * (cand[:, 2:3] > 0)
        fused_np = np.mean([m.cpu().numpy() for m in maps], axis=0)   # contract's numpy mean
        rows.append({"clip": current, "frame": f, "size": size[current], "balls": rec["balls"],
                     "partial": rec["partial"],
                     "points": points(fused_np, threshold, max_balls),
                     "cands": torch.cat([cand, feat], 1).cpu().numpy().astype(np.float16)})

    with contract_backend():
        for b in loader:
            x = b["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = detector(x)
            maps, decs = out["heatmap"].float(), out["dec"]
            for j in range(len(maps)):
                clip, centre = b["clip"][j], int(b["center"][j])
                if clip != current:
                    if pending:
                        finish(max(pending))
                    pending, current = {}, clip
                pending[centre] = {"maps": maps[j], "dec": decs[j],
                                   "partial": bool(b["partial"][j, 1]),
                                   "balls": b["balls"][j, 1, :int(b["ball_count"][j, 1])].tolist()}
                if centre - 1 in pending:
                    finish(centre - 1)
                    pending.pop(centre - 2, None)
        if pending:
            finish(max(pending))
    if len(rows) != len(dataset):
        raise ValueError(f"{len(rows)} rows for {len(dataset)} windows")
    return rows
