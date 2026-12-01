"""FlowHMR MM-DiT over candidate tokens: noise -> K trajectory slots for a whole window.

Streams (FlowHMR naming: motion / text):
  * motion  T*K tokens, frame-major (token = frame * K + slot): noisy (x, y, vis) of a slot;
  * context T*N tokens, frame-major: one per detector candidate (Fourier(x, y), heat, 64-d
    decoder feature); padded candidates / frames are masked as keys.
Blocks are FlowHMR's own ``MMDoubleStreamBlock`` x n_double then ``MMSingleStreamBlock`` x
n_single (adaLN modulation by the diffusion time, RMS qk-norm). Their RoPE is neutralised (all
positions 0): the two streams have different token densities per frame, so a shared 1-D index
is meaningless; frame position enters as an explicit sinusoidal embedding on both streams.

Attention (``narrowband_v2m`` analogue): motion<->motion within +-``mm_band`` frames (None = whole
window; FlowHMR uses narrowband_length 2 s = +-60 frames); motion<->context within +-``band``
frames; context<->context within +-1 frame.

Optional pointer decode head (``pointer=True``): each generated slot token scores the candidate
tokens of its own frame plus a "none" key -> which heatmap peak this slot is. Decoding then takes
that peak's sub-pixel position (learned local heatmap decode); the generated (x, y) is the
fallback when the slot points to none.

Rectified flow as FlowHMR (configs/grpo/model.yml): x_t = (1-t) noise + t x1, t ~ logit-normal
(-0.8, 0.8), ``pred_type: x1`` (the network outputs the clean trajectory), Euler sampling with
v = (x1_hat - x_t) / (1 - t).
"""
import math

import torch
import torch.nn as nn

from flowhmr.network.hymotion_mmdit_for_v2m import MMDoubleStreamBlock, MMSingleStreamBlock
from flowhmr.network.mmdit.modulate_layers import ModulateDiT, modulate

DATA = 3


def sinusoid(pos, dim, scale=10000.0):
    """pos [...] float -> [..., dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(scale) * torch.arange(half, device=pos.device) / half)
    args = pos.float()[..., None] * freqs
    return torch.cat([args.cos(), args.sin()], -1)


def fourier_xy(xy, n_freq=10):
    """xy [..., 2] in [0, 1] -> [..., 4 * n_freq]; top frequency resolves ~1 px at 512."""
    freqs = (2.0 ** torch.arange(n_freq, device=xy.device)) * math.pi
    args = xy[..., None] * freqs                                   # [..., 2, F]
    return torch.cat([args.sin(), args.cos()], -1).flatten(-2)


class ShuttleMMDiT(nn.Module):
    def __init__(self, slots=2, cand_dim=67, dim=256, heads=8, n_double=6, n_single=2,
                 band=3, mlp_ratio=4.0, max_len=4096, pointer=False, mm_band=None):
        super().__init__()
        self.slots, self.dim, self.band, self.mm_band = slots, dim, band, mm_band
        rope = {"max_seq_len": torch.zeros(max_len), "use_real": True}
        blk = dict(num_heads=heads, mlp_ratio=mlp_ratio, dropout=0.0, mlp_act_type="gelu_tanh",
                   qk_norm_type="rms", positional_encoding_cfg=rope)
        self.feat_norm = nn.LayerNorm(cand_dim - 3)
        self.ctx_in = nn.Sequential(nn.Linear(40 + 1 + cand_dim - 3, dim), nn.SiLU(),
                                    nn.Linear(dim, dim))
        self.motion_in = nn.Sequential(nn.Linear(40 + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.slot_embed = nn.Parameter(torch.randn(slots, dim) * 0.02)
        self.frame_proj = nn.Linear(dim, dim)
        self.t_embed = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))
        self.double_blocks = nn.ModuleList(MMDoubleStreamBlock(dim, **blk) for _ in range(n_double))
        self.single_blocks = nn.ModuleList(MMSingleStreamBlock(dim, **blk) for _ in range(n_single))
        self.final_mod = ModulateDiT(dim, factor=2, act_type="silu")
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.out = nn.Linear(dim, DATA)
        nn.init.zeros_(self.out.weight)       # FlowHMR final_layer zero_init
        nn.init.zeros_(self.out.bias)
        self.pointer = pointer
        if pointer:
            self.ptr_norm = nn.LayerNorm(dim)
            self.ptr_q, self.ptr_k = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.ptr_none = nn.Parameter(torch.zeros(dim))

    # ------------------------------------------------------------------ masks
    def mask(self, frame_mask, cand_mask):
        """[B, 1, L, L] bool over [motion; context] (True = may attend)."""
        b, t = frame_mask.shape
        n, k = cand_mask.shape[-1], self.slots
        dev = frame_mask.device
        fm = torch.arange(t, device=dev).repeat_interleave(k)           # frame of motion tokens
        fc = torch.arange(t, device=dev).repeat_interleave(n)
        mm = torch.ones(t * k, t * k, dtype=torch.bool, device=dev) if self.mm_band is None else \
            (fm[:, None] - fm[None, :]).abs() <= self.mm_band
        mc = (fm[:, None] - fc[None, :]).abs() <= self.band
        cc = (fc[:, None] - fc[None, :]).abs() <= 1
        full = torch.cat([torch.cat([mm, mc], 1), torch.cat([mc.T, cc], 1)], 0)
        keys = torch.cat([frame_mask.repeat_interleave(k, 1),
                          (cand_mask & frame_mask[..., None]).reshape(b, t * n)], 1)
        return (full[None] & keys[:, None, :])[:, None]

    # ---------------------------------------------------------------- forward
    def forward(self, x_t, t, cands, cand_mask, frame_mask, return_ptr=False):
        """x_t [B,T,K,3], t [B], cands [B,T,N,C] (x,y in [0,1], heat, feat) -> x1_hat [B,T,K,3]
        (and pointer logits [B,T,K,N+1], last = none, if ``return_ptr``)."""
        b, tt, k, _ = x_t.shape
        n = cands.shape[2]
        frame = self.frame_proj(sinusoid(torch.arange(tt, device=x_t.device), self.dim))  # [T,D]
        ctx = torch.cat([fourier_xy(cands[..., :2]), cands[..., 2:3],
                         self.feat_norm(cands[..., 3:])], -1)
        ctx = (self.ctx_in(ctx) + frame[None, :, None]) * cand_mask[..., None]
        xy = ((x_t[..., :2] + 1) / 2).clamp(-0.5, 1.5)
        motion = self.motion_in(torch.cat([fourier_xy(xy), x_t[..., 2:3]], -1))
        motion = motion + frame[None, :, None] + self.slot_embed[None, None]
        motion, ctx = motion.reshape(b, tt * k, -1), ctx.reshape(b, tt * n, -1)
        adapter = self.t_embed(sinusoid(t * 1000.0, self.dim))[:, None]         # [B,1,D]
        mask = self.mask(frame_mask, cand_mask)
        for blk in self.double_blocks:
            motion, ctx = blk(motion, ctx, adapter, attn_mask=mask)
        x = torch.cat([motion, ctx], 1)
        for blk in self.single_blocks:
            x = blk(x, tt * k, adapter, attn_mask=mask)
        shift, scale = self.final_mod(adapter).chunk(2, -1)
        out = self.out(modulate(self.final_norm(x[:, :tt * k]), shift=shift, scale=scale))
        out = out.view(b, tt, k, DATA)
        if not return_ptr:
            return out
        h = self.ptr_norm(x)
        q = self.ptr_q(h[:, :tt * k]).view(b, tt, k, -1)
        kc = self.ptr_k(h[:, tt * k:]).view(b, tt, n, -1)
        logits = torch.einsum("btkd,btnd->btkn", q, kc)
        logits = logits.masked_fill(~cand_mask[:, :, None], -1e4)
        none = (q * self.ptr_none).sum(-1, keepdim=True)
        return out, torch.cat([logits, none], -1).float() / math.sqrt(self.dim)

    # --------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, cands, cand_mask, frame_mask, steps=10, generator=None):
        """-> (x1 [B,T,K,3], pointer probabilities [B,T,K,N+1] (last = none) or None)."""
        b, tt = frame_mask.shape
        x = torch.randn(b, tt, self.slots, DATA, device=cands.device, generator=generator)
        ptr = None
        for i in range(steps):
            t = torch.full((b,), i / steps, device=cands.device)
            last = self.pointer and i == steps - 1
            res = self.forward(x, t, cands, cand_mask, frame_mask, return_ptr=last)
            x1, ptr = res if last else (res, None)
            x = x + (x1 - x) / (1 - t.view(b, 1, 1, 1)) / steps
        # at the last step x == x1_hat exactly (dt / (1 - t) = 1)
        return x, (ptr.softmax(-1) if ptr is not None else None)


def logit_normal(b, device, mean=-0.8, std=0.8, generator=None):
    return torch.sigmoid(torch.randn(b, device=device, generator=generator) * std + mean)


def pointer_target(x1, cands, cand_mask, tol_px=4.0, w=512, h=288):
    """[B,T,K] index of the nearest live candidate within tol of a visible target slot, else N."""
    n = cands.shape[2]
    t_xy = (x1[..., :2] + 1) / 2 * x1.new_tensor([w, h])                 # [B,T,K,2] px
    c_xy = cands[..., :2] * cands.new_tensor([w, h])                     # [B,T,N,2] px
    d = (t_xy[:, :, :, None] - c_xy[:, :, None]).norm(dim=-1)            # [B,T,K,N]
    d = d.masked_fill(~cand_mask[:, :, None], math.inf)
    dmin, j = d.min(-1)
    ok = (dmin <= tol_px) & (x1[..., 2] > 0)
    return torch.where(ok, j, torch.full_like(j, n))


def flow_loss(model, batch, generator=None, beta_xy=0.01, ptr_w=0.1, partial_mask=False):
    """FlowHMR x1 objective: SmoothL1 of x1_hat vs the clean target.

    x/y only where the target slot is visible (an unseen slot's position is a placeholder);
    visibility on every real frame. Returns (loss, {"xy", "vis"}).
    """
    x1, fm = batch["target"], batch["frame_mask"]
    b = x1.shape[0]
    t = logit_normal(b, x1.device, generator=generator)
    noise = torch.randn(x1.shape, device=x1.device, generator=generator)
    x_t = (1 - t.view(b, 1, 1, 1)) * noise + t.view(b, 1, 1, 1) * x1
    res = model(x_t, t, batch["cands"], batch["cand_mask"], fm, return_ptr=model.pointer)
    pred, logits = res if model.pointer else (res, None)
    vis = (x1[..., 2] > 0) & fm[..., None]
    sl1 = nn.functional.smooth_l1_loss
    xy_err = sl1(pred[..., :2], x1[..., :2], reduction="none", beta=beta_xy).sum(-1)
    xy = (xy_err * vis).sum() / vis.sum().clamp_min(1)
    real = fm[..., None].expand_as(vis)
    if partial_mask and "partial" in batch:
        # an unlabelled slot on a partially labelled frame may be a real ball: no "absent" target
        real = real & ~(batch["partial"][..., None] & (x1[..., 2] <= 0))
    vis_err = sl1(pred[..., 2], x1[..., 2], reduction="none")
    vis_l = (vis_err * real).sum() / real.sum().clamp_min(1)
    parts = {"xy": float(xy), "vis": float(vis_l)}
    loss = xy + vis_l
    if logits is not None:
        tgt = pointer_target(x1, batch["cands"], batch["cand_mask"])
        ce = nn.functional.cross_entropy(logits.flatten(0, 2), tgt.flatten(), reduction="none")
        ce = (ce * real.flatten()).sum() / real.sum().clamp_min(1)
        loss = loss + ptr_w * ce
        parts["ptr"] = float(ce)
    return loss, parts
