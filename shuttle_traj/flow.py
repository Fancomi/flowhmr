"""Trajectory representation and the flow-matching objective of the adapted FlowHMR stage 1.

One trajectory slot = (x, y, visibility) per frame; x/y normalised to the 512x288 input and
mapped to [-1, 1], visibility 0/1 mapped to [-1, 1]. K slots are concatenated per frame, exactly
like FlowHMR's 491-d motion latent per frame, so the flow-matching machinery is unchanged.

Rectified flow (the stage-1 objective of FlowHMR): sample t in [0, 1],
    x_t = (1 - t) * noise + t * target,      v_target = target - noise,
train v_theta(x_t, t, video features) to predict v_target, integrate x from t=1 to t=0 with
Euler steps. Generation is deterministic given the noise.
"""
import torch

VISIBILITY_THRESHOLD = 0.5
DATA_CHANNELS = 3  # x, y, visibility per slot


def to_flow(target):
    """[T, K, 3] in (x, y, visibility) native ranges -> [-1, 1] per channel, [T, K*3]."""
    out = target.clone()
    out[..., 0:2] = target[..., 0:2] * 2.0 - 1.0
    out[..., 2] = target[..., 2] * 2.0 - 1.0
    return out.reshape(*target.shape[:-2], -1)


def from_flow(x, slots=2):
    """[T, K*3] in [-1, 1] -> ([T, K] x in [0, 1], [T, K] y in [0, 1], [T, K] visible bool)."""
    x = x.reshape(*x.shape[:-1], slots, DATA_CHANNELS)
    xy = ((x[..., 0:2] + 1.0) * 0.5).clamp(0.0, 1.0)
    visible = x[..., 2] > VISIBILITY_THRESHOLD
    return xy[..., 0], xy[..., 1], visible


def sample_batch(target, generator=None):
    """target [B, T, K*3] -> (x_t, velocity_target, t [B])."""
    b = target.shape[0]
    t = torch.rand(b, generator=generator, device=target.device, dtype=target.dtype)
    noise = torch.randn(target.shape, generator=generator, device=target.device,
                        dtype=target.dtype)
    view = t.reshape(b, *([1] * (target.dim() - 1)))
    x_t = (1.0 - view) * noise + view * target
    return x_t, target - noise, t


def _slot_weight(velocity, x_t, target, data_channels):
    """Per-entry weight: x/y only where the *clean target* is visible, visibility everywhere."""
    b, timesteps, dim = velocity.shape
    slots = dim // data_channels
    visible = target.reshape(b, timesteps, slots, data_channels)[..., 2:3] > 0.0
    weight = torch.cat([visible.expand(-1, -1, -1, 2), torch.ones_like(visible)], -1)
    return weight.reshape(velocity.shape).to(velocity.dtype)


def flow_loss(velocity, velocity_target, x_t, t, target, data_channels=DATA_CHANNELS,
              position_weight=1.0):
    """The single definition of the training objective (trainer, eval and probe import it).

    * velocity MSE everywhere: the flow-matching objective of FlowHMR stage 1;
    * one-step x1 estimate ``x_t + (1 - t) * v`` against the clean target, like FlowHMR's
      reconstruction term, weighted on visible slots only (an invisible slot keeps its last
      visible position; its x/y is meaningless as a target, its visibility is still trained).

    The two means are further weighted by the mask so the magnitude does not depend on how many
    slots are visible. ``position_weight`` = 1.0 corresponds to FlowHMR's recons weight.

    Returns ``(loss, (velocity_term, position_term))``; velocity_time is scaled by (1 - t) so
    the position term never dominates near t = 0 (where x_t is already the answer).
    """
    b = velocity.shape[0]
    weight = _slot_weight(velocity, x_t, target, data_channels)
    velocity_error = (velocity - velocity_target).square() * weight
    x1 = x_t + (1.0 - t.reshape(b, 1, 1)) * velocity
    position_error = ((x1 - target).square() * weight) * (1.0 - t.reshape(b, 1, 1)) ** 2
    normaliser = weight.mean().clamp_min(1e-6)
    velocity_term = velocity_error.mean() / normaliser
    position_term = position_error.mean() / normaliser
    return velocity_term + position_weight * position_term, (velocity_term, position_term)


def localization_loss(xy, target, data_channels=DATA_CHANNELS):
    """L1 on the deterministic soft-argmax coordinates, visible slots only.

    ``xy`` [B, T, K, 2] in [0, 1], ``target`` [B, T, K*3] in [-1, 1] (visibility at the last
    channel per slot, +1 = visible). Positions are compared in normalised image units and
    scaled by 10 so the gradient is comparable to the flow terms.
    """
    b, timesteps, dim = target.shape
    slots = dim // data_channels
    viewed = target.reshape(b, timesteps, slots, data_channels)
    visible = viewed[..., 2] > 0.0
    want = (viewed[..., 0:2] + 1.0) * 0.5
    error = (xy - want).abs().mean(-1)                      # [B, T, K]
    return 10.0 * (error * visible).sum() / visible.sum().clamp_min(1)


def gaussian_targets(xy, h, w, radius, device=None):
    """[N, K, 2] in [0, 1] -> [N*K, h, w] Gaussian blobs (the dinov3 branch's heatmap target).

    ``radius`` is in map pixels; a blob is centred at the continuous position, so the target is
    smooth and the soft-argmax expectation can interpolate below the map stride.
    """
    n, k, _ = xy.shape
    ys = (torch.arange(h, device=xy.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=xy.device, dtype=torch.float32) + 0.5) / w
    cx = xy[..., 0].reshape(-1, 1, 1)
    cy = xy[..., 1].reshape(-1, 1, 1)
    dist2 = (xs.view(1, 1, -1) - cx) ** 2 * (w / h) ** 2 + (ys.view(1, -1, 1) - cy) ** 2
    return torch.exp(-dist2 / (2 * (radius / max(h, w)) ** 2)).reshape(n * k, h, w)


def heatmap_loss(logits, xy, visible, radius=1.0):
    """Focal BCE (dinov3's ``focal_loss``) of the slot logit maps against Gaussian blobs.

    ``logits`` [N, K, h, w], ``xy`` [N, K, 2] in [0, 1], ``visible`` [N, K] bool. Only visible
    slots are supervised; the probability-weighted focal form is the one the baseline uses.
    """
    n, k, h, w = logits.shape
    target = gaussian_targets(xy, h, w, radius)
    prob = torch.sigmoid(logits.reshape(n * k, h, w).float()).clamp(1e-6, 1 - 1e-6)
    pos = -(1 - prob).square() * target * torch.log(prob)
    neg = -prob.square() * (1 - target) * torch.log1p(-prob)
    loss = (pos + neg).mean(dim=(1, 2)).reshape(n, k)
    mask = visible.float()
    return (loss * mask).sum() / mask.sum().clamp_min(1)
