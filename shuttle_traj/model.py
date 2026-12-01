"""Whole-video shuttle trajectory generator: DINOv3 ConvNeXt-tiny features -> temporal MMDiT.

Adapted from FlowHMR's stage-1 network (``flowhmr/network/hymotion_mmdit_for_v2m.py``): the
flow-matching MMDiT maps a noisy motion latent + per-frame video context + diffusion time to a
velocity field. Two changes turn it into a whole-video *multi-trajectory* generator:

  * motion latent: K trajectory slots x (x, y, visibility) per frame, i.e. ``K*3`` numbers per
    frame (SMPL-H body motion's 491 numbers per frame in FlowHMR).
  * conditioning: per-frame features of the pretrained DINOv3 ConvNeXt-tiny encoder (the
    encoder validated by the sport360_tracknetv5 ``dinov3-convnext-encoder`` branch) instead of
    per-frame SAM-3D features + camera rotation.

Sequence layout (``ET`` = latent tokens ``slots*T``, ``CT`` = context tokens ``slots*T``):
latent tokens are ordered slot-major (slot 0 of every frame, then slot 1, ...), context tokens
the same, so a slot's conditioning shares its layout. ``narrowband`` mask: a latent token sees
its own slot over the whole clip and the other slots within ``+-band`` frames (FlowHMR's
``mask_mode``); the last block is a joint single stream. Euler sampling integrates the learned
velocity from pure noise (t=1) to the trajectory (t=0).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import DINOv3ConvNeXtTiny

DATA_DIM = 3  # x, y, visibility per slot


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbed(nn.Module):
    """Sinusoidal diffusion-time embedding + 2-layer MLP (FlowHMR ``time_factor``)."""

    def __init__(self, dim, time_factor=1000.0):
        super().__init__()
        self.dim, self.time_factor = dim, time_factor
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t.float().reshape(-1, 1) * self.time_factor * freqs
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class DoubleStreamBlock(nn.Module):
    """MMDiT block: own QKV/MLP per stream, one joint attention (FlowHMR MMDoubleStreamBlock)."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = num_heads
        self.qkv_latent = nn.Linear(dim, dim * 3, bias=False)
        self.qkv_ctx = nn.Linear(dim, dim * 3, bias=False)
        self.norm_ctx = nn.LayerNorm(dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim)
        hidden = int(dim * mlp_ratio)
        self.mlp_latent = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.mlp_ctx = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.gamma_latent = nn.Parameter(torch.zeros(dim))
        self.gamma_ctx = nn.Parameter(torch.zeros(dim))
        self.gamma_mlp = nn.Parameter(torch.zeros(dim))

    def forward(self, latent, ctx, mask=None):
        b, tl, d = latent.shape
        tc = ctx.shape[1]
        h, dh = self.heads, d // self.heads
        q, k, v = self.qkv_latent(latent).view(b, tl, 3, h, dh).permute(2, 0, 3, 1, 4)
        cq, ck, cv = self.qkv_ctx(ctx).view(b, tc, 3, h, dh).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(
            torch.cat([cq, q], 2), torch.cat([ck, k], 2), torch.cat([cv, v], 2), attn_mask=mask)
        out = self.proj(out.permute(0, 2, 1, 3).reshape(b, tl + tc, d))
        c_delta, l_delta = out.split([tc, tl], 1)
        latent = latent + self.gamma_latent * l_delta
        ctx = self.norm_ctx(ctx + self.gamma_ctx * c_delta)
        latent = latent + self.gamma_mlp * self.mlp_latent(latent)
        ctx = ctx + self.mlp_ctx(ctx)
        return latent, ctx


class SingleStreamBlock(nn.Module):
    """Joint self-attention + MLP over ``[context; latent]`` (FlowHMR MMSingleStreamBlock)."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = num_heads
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.gamma_mlp = nn.Parameter(torch.zeros(dim))

    def forward(self, latent, ctx, mask=None):
        b, tl, d = latent.shape
        tc = ctx.shape[1]
        h, dh = self.heads, d // self.heads
        tok = torch.cat([ctx, latent], 1)
        q, k, v = self.qkv(self.norm(tok)).view(b, tl + tc, 3, h, dh).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        tok = tok + self.gamma * out.permute(0, 2, 1, 3).reshape(b, tl + tc, d)
        tok = tok + self.gamma_mlp * self.mlp(tok)
        c_delta, l_delta = tok.split([tc, tl], 1)
        return latent + l_delta, ctx + c_delta


class ShuttleFlowModel(nn.Module):
    """Rectified flow over K per-frame trajectory slots, conditioned on whole-video features.

    ``forward(frames, x_t, t)`` maps [B, T, 3, H, W] frames in [0, 1], the noisy latent
    [B, T, K*3] and the time [B] (0 = noise, 1 = data, as in ``flow.sample_batch``) to a
    velocity [B, T, K*3].
    """

    def __init__(self, slots=2, latent_dim=96, feat_dim=512, num_layers=12, num_heads=8,
                 mlp_ratio=4.0, max_frames=2048, band=8, pooled_dim=1024, time_factor=1000.0,
                 encoder_stage=1):
        super().__init__()
        self.slots, self.latent_dim = int(slots), int(latent_dim)
        self.feat_dim, self.band, self.max_frames = int(feat_dim), int(band), int(max_frames)
        self.encoder = DINOv3ConvNeXtTiny()
        self.encoder_stage = int(encoder_stage)
        enc_channels = (96, 192, 384, 768)[self.encoder_stage]   # stride 1/4, 1/8, 1/16, 1/32
        self.enc_channels = enc_channels
        # Per-frame conditioner: encoder map -> ``latent_dim`` channels -> one token / frame.
        self.map_proj = nn.Conv2d(enc_channels, self.latent_dim, 1)
        self.pool_proj = nn.Linear(enc_channels, pooled_dim)
        # Deterministic high-resolution localization: one logit map per slot at the encoder
        # map's resolution, soft-argmax -> sub-token (x, y). The flow head alone cannot reach
        # the contract's 10 px on 1280x720: a per-frame token is global, so position has to be
        # read out spatially. This is the hybrid (generative trajectory + detector head).
        # Upsampling decoder (the dinov3 branch's neck role): stride-4 -> stride-1 of the
        # 288x512 input (1/4 -> 1/8 -> 1/16 -> 1/32 of the original image; the ball is ~2-4 px
        # original, so a stride-1 map is where a 10 px match becomes reachable).
        # A shuttle is ~1 px after the 288x512 cache; at 1/8 it is 0.25 px and no head can peak
        # on it (measured: near-uniform logits, constant centre prediction). At 1/2 it is ~1 px.
        self.dec = nn.Sequential(nn.Conv2d(enc_channels, 128, 3, padding=1), nn.GELU(),
                                 nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(128, 96, 3, padding=1), nn.GELU(),
                                 nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(96, 64, 3, padding=1), nn.GELU(),
                                 nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.loc_head = nn.Conv2d(64, self.slots, 1)
        self.frame_mlp = nn.Sequential(nn.Linear(self.latent_dim + pooled_dim, feat_dim),
                                       nn.SiLU(), nn.Linear(feat_dim, feat_dim))
        self.latent_in = nn.Linear(DATA_DIM, self.latent_dim)
        self.latent_slot = nn.Embedding(self.slots, self.latent_dim)
        self.latent_time = nn.Embedding(self.max_frames, self.latent_dim)
        self.slot_embed = nn.Embedding(self.slots, feat_dim)   # context token of a slot
        self.ctx_time = nn.Embedding(self.max_frames, feat_dim)  # + frame position in context
        self.time_embed = TimestepEmbed(feat_dim, time_factor)
        self.time_proj = nn.Linear(feat_dim, feat_dim * 2)
        self.blocks = nn.ModuleList(DoubleStreamBlock(feat_dim, num_heads, mlp_ratio)
                                    for _ in range(num_layers - 1))
        self.latent_to_feat = nn.Linear(self.latent_dim, feat_dim)
        self.final = SingleStreamBlock(feat_dim, num_heads, mlp_ratio)
        self.norm_out = nn.LayerNorm(feat_dim, eps=1e-6)
        self.head = nn.Linear(feat_dim, DATA_DIM)
        for table in (self.latent_slot, self.latent_time, self.slot_embed, self.ctx_time):
            nn.init.normal_(table.weight, std=0.02)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ---------------------------------------------------------------- encoder
    def encode_video(self, frames):
        """[B, T, 3, H, W] -> (maps, context tokens, soft-argmax coordinates [0, 1]).

        ``maps`` carry the spatial grid for the localization head, ``tokens`` the per-frame
        global context of the flow trunk.
        """
        b, t = frames.shape[:2]
        feats = self.encoder(frames.reshape(b * t, *frames.shape[2:]))[self.encoder_stage]
        pooled = F.adaptive_avg_pool2d(feats, 1).flatten(1)
        spatial = self.map_proj(feats)                                      # [B*T, D, h, w]
        h, w = spatial.shape[-2:]
        frame_tok = torch.cat([spatial.flatten(2).mean(-1), self.pool_proj(pooled)], -1)
        frame_tok = self.frame_mlp(frame_tok)
        logits = self.loc_head(self.dec(feats))                             # [B*T, K, h/2, w/2]
        xy = self.soft_argmax(logits)                                       # [B*T, K, 2]
        return (spatial.view(b, t, self.latent_dim, h, w),
                frame_tok.view(b, t, self.feat_dim),
                xy.view(b, t, self.slots, 2),
                logits.view(b, t, self.slots, *logits.shape[-2:]))

    @staticmethod
    def soft_argmax(logits):
        """[N, K, h, w] logits -> [N, K, 2] (x, y) in [0, 1] as the distribution's mean."""
        n, k, h, w = logits.shape
        prob = torch.softmax(logits.reshape(n, k, h * w).float(), -1)
        ys = (torch.arange(h, device=logits.device, dtype=prob.dtype) + 0.5) / h
        xs = (torch.arange(w, device=logits.device, dtype=prob.dtype) + 0.5) / w
        grid_y = ys.repeat_interleave(w)
        grid_x = xs.repeat(h)
        mean = prob @ torch.stack([grid_x, grid_y], -1)                    # [N, K, 2]
        return mean.clamp(0.0, 1.0)

    # ------------------------------------------------------------------ masks
    def attention_mask(self, t, device):
        """[(2*T*K), (2*T*K)] bool, True = may attend (context first, then latent)."""
        k, n = self.slots, t * self.slots
        i = torch.arange(n, device=device)          # frame-major: token = frame * K + slot
        slots, frames = i % k, i // k
        same_slot = slots[:, None] == slots[None, :]
        band_ok = (frames[:, None] - frames[None, :]).abs() <= self.band
        lb = same_slot | band_ok                     # latent <-> latent
        lc = same_slot                               # latent -> context
        cc = torch.ones(n, n, dtype=torch.bool, device=device)   # context <-> context
        mask = torch.cat([torch.cat([cc, lc.T], 1),
                          torch.cat([lc, lb], 1)], 0)
        return mask

    # -------------------------------------------------------------- forward
    def forward(self, frames, x_t, t, cache=None, return_aux=False):
        """Velocity at (frames, x_t, t). ``cache`` = a previous ``encode_video`` result; the
        Euler rollout passes it so the frozen encoder runs once per window instead of once per
        sampling step (the encoder is by far the most expensive part).

        ``return_aux=True`` returns ``(velocity, {"loc": xy, "loc_logits": logits})`` -- the
        localization-head outputs of this very call, which the trainer supervises. They carry
        gradients only when the encoder ran here (``cache is None``); with a cache they are the
        cached (no-grad) tensors. ``forward`` has no side effects on the module."""
        b, timesteps, _ = x_t.shape
        k = self.slots
        if cache is None:
            spatial, frame_tok, xy, logits = self.encode_video(frames)
        else:
            spatial, frame_tok, xy, logits = cache
        per_slot = x_t.view(b, timesteps, k, DATA_DIM)
        latent = self.latent_in(per_slot)                                   # [B, T, K, D]
        latent = latent + self.latent_time.weight[:timesteps].view(1, timesteps, 1, -1) \
            + self.latent_slot.weight.view(1, 1, k, -1)
        latent = self.latent_to_feat(latent.reshape(b, timesteps * k, self.latent_dim))
        shift, scale = self.time_proj(self.time_embed(t)).chunk(2, -1)      # [B, feat_dim]
        latent = latent * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        ctx = frame_tok.repeat_interleave(k, dim=1) \
            + self.slot_embed.weight.repeat(timesteps, 1).view(1, timesteps, k, -1).reshape(
                1, timesteps * k, -1) \
            + self.ctx_time.weight[:timesteps].repeat_interleave(k, 0).view(
                1, timesteps * k, -1)   # [B, T*K, feat_dim]
        mask = self.attention_mask(timesteps, frames.device)
        for block in self.blocks:
            latent, ctx = block(latent, ctx, mask)
        latent, _ = self.final(latent, ctx, mask)
        velocity = self.head(self.norm_out(latent)).view(b, timesteps * k, DATA_DIM).reshape(
            b, timesteps, k * DATA_DIM)   # per-slot head [B, T*K, 3] -> frame-major latent
        if return_aux:
            return velocity, {"loc": xy, "loc_logits": logits}
        return velocity

    # -------------------------------------------------------------- sampling
    @torch.no_grad()
    def localize(self, frames):
        """Deterministic per-frame slot coordinates [B, T, K, 2] in [0, 1] (no sampling)."""
        return self.encode_video(frames)[2]

    @torch.no_grad()
    def sample(self, frames, steps=16, generator=None, return_latent=False):
        """Euler integration of ``dx/dt = v(x, t)`` from noise (t=0) to the trajectory (t=1).

        The training convention (``flow.sample_batch``) is ``x_t = (1-t)*noise + t*target``, so
        t=0 is noise and t=1 is data and the velocity field points from noise to data; the
        rollout must therefore start at t=0 and *add* ``v/steps``.
        """
        b, timesteps = frames.shape[:2]
        x = torch.randn(b, timesteps, self.slots * DATA_DIM, device=frames.device,
                        generator=generator, dtype=torch.float32)
        cache = self.encode_video(frames)   # frozen encoder: once per window, not per step
        for step in range(steps):
            t = torch.full((b,), step / steps, device=frames.device)
            velocity = self.forward(frames, x, t, cache=cache)
            x = x + velocity / steps          # dx/dt, t: 0 -> 1
        return (x, cache) if return_latent else x
