"""Auxiliary attention losses. All of them see the same q, k and the same softmax over garment tokens."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# CORAL's weights and threshold are defined on a 64x48 token grid (1024x768).
CORAL_GRID_H = 64


class Predictor(nn.Module):
    """Per-token MLP. It must never see person tokens."""

    def __init__(self, dim, cond_dim, width=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, width), nn.GELU(), nn.Linear(width, dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, r, e):
        return r + self.net(torch.cat([r, e], dim=-1))


def sincos(x, dim, max_period=10000.0):
    """x: [...] -> [..., dim]"""
    freq = torch.exp(-math.log(max_period) * torch.arange(dim // 2, device=x.device) / (dim // 2))
    a = x.float()[..., None] * freq
    return torch.cat([a.sin(), a.cos()], dim=-1)


def grid_coords(h, w, device=None):
    """Token coordinates (y, x), [h*w, 2]."""
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([y, x], dim=-1).reshape(-1, 2).float()


COND_POS, COND_T, POSE_DIM = 64, 32, 128
COND_DIM = COND_POS + COND_T + POSE_DIM


def predictor_condition(pose_latent, t, grid):
    """Position + pose latent of the same token + noise level. pose_latent: [B, P, 128], t: [B]."""
    b, p, _ = pose_latent.shape
    c = grid_coords(*grid, device=pose_latent.device)
    pos = torch.cat([sincos(c[:, 0], COND_POS // 2, 100.0), sincos(c[:, 1], COND_POS // 2, 100.0)], -1)
    tt = sincos(t * 1000, COND_T)
    return torch.cat([pos.expand(b, -1, -1), tt[:, None].expand(-1, p, -1), pose_latent.float()], -1)


def attention_map(q, k, tau=1.0):
    """Head-averaged person->garment attention. q: [B,H,P,d], k: [B,H,G,d] -> [B,P,G]"""
    q, k = q.float(), k.float()
    logits = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5 * tau)
    return logits.softmax(dim=-1).mean(dim=1)


def masked_mean(x, mask):
    m = mask.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


def route_loss(attn, z, s, e, mask, predictor=None, beta=0.5):
    """
    attn: [B, P, G]  z: [B, G, D] garment features  s: [B, P, D] person features
    e: [B, P, E] predictor condition  mask: [B, P]
    """
    z = F.normalize(z.detach().float(), dim=-1)
    s = F.normalize(s.detach().float(), dim=-1)
    r = attn @ z
    p = r if predictor is None else predictor(r, e)
    pred = (p - s).pow(2).sum(-1)
    var = 1.0 - r.pow(2).sum(-1)
    return masked_mean(pred + beta * var, mask), {
        "pred": masked_mean(pred, mask).detach(),
        "var": masked_mean(var, mask).detach(),
    }


@torch.no_grad()
def cycle_matches(s, z, grid, gamma):
    """
    Pseudo ground truth, CORAL eq. 13: nearest neighbour person->garment, kept if garment->person returns
    within gamma tokens (measured on CORAL's 64x48 grid).
    Returns target indices [B, P] and a reliability mask [B, P].
    """
    sim = F.normalize(s.float(), dim=-1) @ F.normalize(z.float(), dim=-1).transpose(1, 2)
    fwd = sim.argmax(-1)
    back = sim.argmax(1).gather(1, fwd)
    c = grid_coords(*grid, device=s.device) * (CORAL_GRID_H / grid[0])
    return fwd, (c[back] - c[None]).norm(dim=-1) <= gamma


def coral_loss(attn, z, s, mask, grid, w_corr=0.01, w_ent=0.1, gamma=3.0):
    """
    Re-implementation of CORAL (eqs. 15-19). Coordinates are expressed on the paper's 64x48 grid, so the
    original corr/ent ratio keeps its meaning at 512x384.
    """
    target, reliable = cycle_matches(s, z, grid, gamma)
    m = mask.float() * reliable.float()
    c = grid_coords(*grid, device=attn.device) * (CORAL_GRID_H / grid[0])
    corr = (attn @ c - c[target]).pow(2).sum(-1)
    ent = -(attn * attn.clamp_min(1e-12).log()).sum(-1)
    corr, ent = masked_mean(corr, m), masked_mean(ent, m)
    return w_corr * corr + w_ent * ent, {
        "corr": corr.detach(), "ent": ent.detach(), "reliable": masked_mean(reliable.float(), mask),
    }


def leffa_loss(attn, person, garment, pixel_mask, grid):
    """
    Leffa (eqs. 3-4): attention -> flow field, upsampled, warps the garment image.
    attn must be computed with tau=2. person/garment: [B,3,H,W] in [-1,1], pixel_mask: [B,1,H,W].
    Mean instead of sum over pixels; the scale is absorbed by the gradient-ratio rule for lambda.
    """
    h, w = grid
    c = grid_coords(h, w, device=attn.device)
    xy = torch.stack([c[:, 1] / (w - 1), c[:, 0] / (h - 1)], -1) * 2 - 1
    flow = (attn @ xy).transpose(1, 2).reshape(-1, 2, h, w)
    flow = F.interpolate(flow, size=person.shape[-2:], mode="bilinear", align_corners=True)
    warped = F.grid_sample(garment, flow.permute(0, 2, 3, 1), align_corners=True)
    return masked_mean((warped - person).pow(2).mean(1, keepdim=True), pixel_mask), {}


def beta_at(step, steps, beta_max=0.5, start=0.25, end=0.75):
    """0 in the first quarter, linear up to beta_max at three quarters, then constant."""
    x = step / max(steps, 1)
    return beta_max * min(max((x - start) / (end - start), 0.0), 1.0)
