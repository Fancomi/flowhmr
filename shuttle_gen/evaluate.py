"""Decode whole clips with the generator and score them with the contract.

Each clip is covered by windows of ``length`` frames at stride ``length // 2``; a frame takes
the prediction of the window in which it is most central. A slot is a point when its
visibility > 0. Points are in 288x512 input px (the rows' space).

Decode modes:
  raw  - the generated (x, y) as is (the generator alone);
  snap - (x, y) moved to the nearest detector candidate within ``snap_px`` (else kept): the
         "local heatmap correction" of the handoff, since candidates are heatmap peaks;
  ptr  - (pointer head only) the slot's most likely candidate when p(none) < 0.5, else the
         generated (x, y); visibility is the generated one. ``to_rows(gate=...)`` variants:
         "vis" (default) / "ptr" (emit iff p(none) < none_thr, pointed peak only) /
         "or" (vis or pointer).
"""
import numpy as np
import torch

from shuttle_tracks.scoring import summary

from .data import H, W, GenWindows


@torch.no_grad()
def generate(model, clips, length=64, batch=64, steps=10, seed=0, device="cuda"):
    """-> per clip float32 [F, K, 5] (x px, y px, visibility in [-1, 1], best candidate index,
    p(none)); without a pointer head the last two are -1 and 1."""
    ds = GenWindows(clips, length=length, stride=max(1, length // 2), train=False,
                    slots=model.slots)
    out = [np.zeros((len(c["rows"]), model.slots, 5), np.float32) for c in clips]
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
            if ptr is None:
                extra = torch.stack([torch.full(x.shape[:3], -1.0, device=x.device),
                                     torch.ones(x.shape[:3], device=x.device)], -1)
            else:
                extra = torch.stack([ptr[..., :-1].argmax(-1).float(), ptr[..., -1]], -1)
            x = torch.cat([x.float(), extra.float()], -1).cpu().numpy()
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


def pointed(gc):
    """[F, K, 5] generation -> [F, K] int candidate index the slot emits (-1 = nothing)."""
    ok = (gc[..., 2] > 0) & (gc[..., 4] < 0.5) & (gc[..., 3] >= 0)
    return np.where(ok, gc[..., 3], -1).astype(np.int64)


def votes_from_pointers(ptrs, n_cand):
    """[S][F, K] pointers of S samples (one clip) -> [F, N] vote fractions."""
    v = np.zeros((ptrs[0].shape[0], n_cand), np.float32)
    for p in ptrs:
        hit = np.zeros(v.shape, dtype=bool)
        f, k = np.nonzero(p >= 0)
        hit[f, p[f, k]] = True
        v += hit
    return v / len(ptrs)


def generate_pointers(model, clips, samples=8, seed=0, **kw):
    """-> per clip [S][F, K] pointers (the per-sample trajectories behind the votes)."""
    out = [[] for _ in clips]
    for s in range(samples):
        for o, gc in zip(out, generate(model, clips, seed=seed + s, **kw)):
            o.append(pointed(gc))
    return out


def generate_votes(model, clips, samples=8, seed=0, **kw):
    """Pointer-head ensemble: -> per clip float32 [F, N] fraction of the ``samples`` noise draws
    in which some visible slot points (p(none) < 0.5) at each candidate."""
    return [votes_from_pointers(p, c["cands"].shape[1])
            for p, c in zip(generate_pointers(model, clips, samples, seed, **kw), clips)]


def track_votes(ptrs, n_cand, min_len=1):
    """Trajectory-level support. Each sample's slot is cut into segments of consecutive frames
    with a pointer; a segment's support = mean per-frame vote of the peaks it points at. Returns
    [F, N] = max support of any segment (length >= ``min_len``) through that candidate, so a peak
    the majority skips on one frame is kept when it sits inside a track the samples agree on."""
    votes = votes_from_pointers(ptrs, n_cand)
    sup = np.zeros_like(votes)
    for p in ptrs:
        for k in range(p.shape[1]):
            col, f = p[:, k], 0
            while f < len(col):
                if col[f] < 0:
                    f += 1
                    continue
                e = f
                while e < len(col) and col[e] >= 0:
                    e += 1
                if e - f >= min_len:
                    fr = np.arange(f, e)
                    s = votes[fr, col[f:e]].mean()
                    np.maximum.at(sup, (fr, col[f:e]), s)
                f = e
    return votes, sup


def combine_rows(clips, votes, sup, thr=0.5, seg_thr=1.1, max_balls=2):
    """Emit a candidate when vote >= thr or its best trajectory support >= seg_thr."""
    keep = [np.where((v >= thr) | (s >= seg_thr), np.maximum(v, 1e-3), 0.0)
            for v, s in zip(votes, sup)]
    return votes_to_rows(clips, keep, 1e-3, max_balls)


def votes_to_rows(clips, votes, thr=0.5, max_balls=2):
    """Contract rows: candidates with vote >= thr, most voted first, at most ``max_balls``."""
    rows = []
    for clip, vc in zip(clips, votes):
        cands = clip["cands"].astype(np.float32)
        for r, vf, cf in zip(clip["rows"], vc, cands):
            order = [j for j in np.argsort(-vf, kind="stable") if vf[j] >= thr][:max_balls]
            rows.append(dict(r, points=[[float(cf[j, 0]), float(cf[j, 1])] for j in order]))
    return rows


def to_rows(clips, gen, snap_px=None, vis_thr=0.0, use_ptr=False, gate="vis", none_thr=0.5):
    """Contract rows with generator points (optionally pointer-decoded / snapped to candidates)."""
    rows = []
    for clip, g in zip(clips, gen):
        cands = clip["cands"].astype(np.float32)
        for r, gf, cf in zip(clip["rows"], g, cands):
            pts = []
            for x, y, v, j, p_none in gf:
                pointed = j >= 0 and p_none < none_thr
                if gate == "ptr":
                    keep = pointed
                elif gate == "or":
                    keep = v > vis_thr or pointed
                else:
                    keep = v > vis_thr
                if not keep:
                    continue
                if use_ptr and pointed:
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
