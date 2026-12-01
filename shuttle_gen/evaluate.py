"""Decode whole clips with the generator and score them with the contract.

Each clip is covered by windows of ``length`` frames at stride ``length // 2``; a frame takes
the prediction of the window in which it is most central. A slot is a point when its
visibility > 0. Points are in 288x512 input px (the rows' space).

Decode modes:
  raw  - the generated (x, y) as is (the generator alone);
  snap - (x, y) moved to the nearest detector candidate within ``snap_px`` (else kept): the
         "local heatmap correction" of the handoff, since candidates are heatmap peaks;
  ptr  - (pointer head only) the candidate the slot points to; generated (x, y) if it points to
         none. Visibility is always the generated one.
"""
import numpy as np
import torch

from shuttle_tracks.scoring import summary

from .data import H, W, GenWindows


@torch.no_grad()
def generate(model, clips, length=64, batch=64, steps=10, seed=0, device="cuda"):
    """-> per clip float32 [F, K, 4] (x px, y px, visibility in [-1, 1], pointer index or -1)."""
    ds = GenWindows(clips, length=length, stride=max(1, length // 2), train=False)
    out = [np.zeros((len(c["rows"]), model.slots, 4), np.float32) for c in clips]
    best = [np.full(len(c["rows"]), np.inf) for c in clips]
    gen = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    for lo in range(0, len(ds), batch):
        items = [ds[i] for i in range(lo, min(len(ds), lo + batch))]
        b = {k: torch.stack([it[k] for it in items]).to(device)
             for k in ("cands", "cand_mask", "frame_mask")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x, ptr = model.sample(b["cands"], b["cand_mask"], b["frame_mask"], steps=steps,
                                  generator=gen)
            n_cand = b["cands"].shape[2]
            ptr = torch.full(x.shape[:3], -1, device=x.device) if ptr is None else \
                torch.where(ptr == n_cand, -1, ptr)
            x = torch.cat([x.float(), ptr[..., None].float()], -1).cpu().numpy()
        for it, xi in zip(items, x):
            ci, s = it["clip"], it["start"]
            n = int(it["frame_mask"].sum())
            centrality = np.abs(np.arange(n) - (length - 1) / 2)
            take = centrality < best[ci][s:s + n]
            best[ci][s:s + n][take] = centrality[take]
            out[ci][s:s + n][take] = xi[:n][take]
    for o in out:
        o[..., 0] = (o[..., 0] + 1) / 2 * W
        o[..., 1] = (o[..., 1] + 1) / 2 * H
    return out


def to_rows(clips, gen, snap_px=None, vis_thr=0.0, use_ptr=False):
    """Contract rows with generator points (optionally pointer-decoded / snapped to candidates)."""
    rows = []
    for clip, g in zip(clips, gen):
        cands = clip["cands"].astype(np.float32)
        for r, gf, cf in zip(clip["rows"], g, cands):
            pts = []
            for x, y, v, j in gf:
                if v <= vis_thr:
                    continue
                if use_ptr and j >= 0:
                    x, y = float(cf[int(j), 0]), float(cf[int(j), 1])
                elif snap_px is not None:
                    valid = cf[:, 2] > 0
                    if valid.any():
                        d = np.hypot(cf[:, 0] - x, cf[:, 1] - y)
                        d[~valid] = np.inf
                        j = int(np.argmin(d))
                        if d[j] <= snap_px:
                            x, y = float(cf[j, 0]), float(cf[j, 1])
                pts.append([float(x), float(y)])
            rows.append(dict(r, points=pts))
    return rows


def score(model, split_clips, sources, snap_px=4.0, **kw):
    """{mode: summary} over {split: clips}; modes raw / snap."""
    gens = {s: generate(model, c, **kw) for s, c in split_clips.items()}
    out = {}
    modes = [("raw", None, False), ("snap", snap_px, False)]
    if model.pointer:
        modes.append(("ptr", None, True))
    for mode, snap, ptr in modes:
        table = {s: to_rows(split_clips[s], gens[s], snap, use_ptr=ptr) for s in split_clips}
        out[mode] = summary(table, sources)
    return out


def slot_hits(pred, target, frame_mask, tol_px=4.0):
    """Fraction of visible target slots matched (any predicted visible slot within tol, input px)
    and fraction of predicted points that are false. pred/target [B,T,K,3] in [-1, 1]."""
    scale = torch.tensor([W / 2, H / 2], device=pred.device)
    p_xy, t_xy = pred[..., :2] * scale, target[..., :2] * scale
    p_vis = (pred[..., 2] > 0) & frame_mask[..., None]
    t_vis = (target[..., 2] > 0) & frame_mask[..., None]
    d = (p_xy[..., :, None, :] - t_xy[..., None, :, :]).norm(dim=-1)     # [B,T,Kp,Kt]
    ok = (d < tol_px) & p_vis[..., :, None] & t_vis[..., None, :]
    hit = ok.any(-2) & t_vis
    false = p_vis & ~ok.any(-1)
    return {"recall": float(hit.sum() / t_vis.sum().clamp_min(1)),
            "false_rate": float(false.sum() / p_vis.sum().clamp_min(1))}
