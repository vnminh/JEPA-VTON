"""Flow-matching loss, auxiliary loss of each variant, and the rule that sets lambda."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import losses as L
from .data import BatchPlan, Cache

# variant: (encoder, loss, target features taken from another person)
VARIANTS = {
    "base": (None, None, False),
    "R0": (None, None, False),
    "A": ("dino", "coral", False),
    "B": ("dino", "route", False),
    "C": ("vjepa", "coral", False),
    "D": ("vjepa", "route", False),
    "X": ("vjepa", "route", True),
    "L": (None, "leffa", False),
}


def load_blocks(path):
    return tuple(json.loads(Path(path).read_text())["blocks"])


def noise_and_t(seed, micro, batch, shape, mean, std):
    """Depends only on (seed, micro-batch index): identical across variants."""
    s = int(np.random.SeedSequence([seed, micro]).generate_state(1)[0])
    g = torch.Generator().manual_seed(s)
    t = torch.sigmoid(torch.randn(batch, generator=g) * std + mean)
    return torch.randn((batch, *shape), generator=g), t


class AuxLoss(nn.Module):
    def __init__(self, cfg, variant, grid, feat_dim=None):
        super().__init__()
        self.cfg, self.grid = cfg.aux, tuple(grid)
        self.encoder, self.kind, self.shuffled = VARIANTS[variant]
        self.predictor = None
        if self.kind == "route":
            # Own RNG scope: creating the predictor must not shift any other random stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg.train.seed)
                self.predictor = L.Predictor(feat_dim, L.COND_DIM, cfg.aux.predictor_width)
        if self.encoder and cfg.aux.feature_center:
            cache = Cache(cfg, "train")
            for k in ("person", "garment"):
                self.register_buffer(f"mean_{k}", torch.from_numpy(np.array(cache.open(f"{self.encoder}_{k}_mean"))))

    def _center(self, x, which):
        return x - getattr(self, f"mean_{which}") if self.cfg.feature_center else x

    def forward(self, qk, batch, t, beta):
        active = (t <= self.cfg.t_max)
        mask = batch["mask"].float() * active[:, None]
        total, logs = 0.0, {}
        for q, k in qk.values():
            attn = L.attention_map(q, k, self.cfg.leffa_tau if self.kind == "leffa" else 1.0)
            if self.kind == "route":
                e = L.predictor_condition(batch["cond"][:, 1], t, self.grid)
                loss, info = L.route_loss(attn, self._center(batch["z"], "garment"), self._center(batch["s"], "person"),
                                          e, mask, self.predictor, beta)
            elif self.kind == "coral":
                c = self.cfg
                loss, info = L.coral_loss(attn, self._center(batch["z"], "garment"), self._center(batch["s"], "person"),
                                          mask, self.grid, c.coral_corr, c.coral_ent, c.coral_gamma)
            else:
                px = batch["mask_px"] * active.view(-1, 1, 1, 1)
                loss, info = L.leffa_loss(attn, batch["person_px"], batch["garment_px"], px, self.grid)
            total = total + loss / len(qk)
            for name, v in info.items():
                logs[name] = logs.get(name, 0.0) + v / len(qk)
        return total, logs


def compute_losses(model, aux, batch, noise, t, text, blocks=(), beta=0.0):
    """Returns (generation loss, auxiliary loss or None, logs)."""
    x0 = batch["x0"]
    tt = t[:, None, None]
    x_t = (1 - tt) * x0 + tt * noise
    use_aux = aux is not None and aux.kind is not None
    with torch.autocast(x0.device.type, torch.bfloat16):
        v, qk = model(x_t, batch["cond"], t, text, capture=blocks if use_aux else ())
    gen = (v.float() - (noise - x0)).pow(2).mean()
    if not use_aux:
        return gen, None, {}
    with torch.autocast(x0.device.type, enabled=False):
        a, logs = aux(qk, batch, t, beta)
    return gen, a, logs


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def grad_norm(params):
    g = [p.grad.norm() for p in params if p.grad is not None]
    return torch.stack(g).norm().item() if g else 0.0


def calibrate_lambda(model, aux, data, text, blocks, cfg, device):
    """
    lambda = grad_ratio * |grad gen| / |grad aux| over the LoRA parameters, averaged over a few effective batches
    taken from a stream that training does not use.
    """
    tr, seed = cfg.train, cfg.train.seed + 100_000
    n = cfg.aux.calib_batches
    params = model.lora_parameters()
    norms = {"gen": [], "aux": []}
    for which in norms:
        plan = iter(BatchPlan(len(data), tr.batch, seed, 0, n * tr.accum))
        for i in range(n):
            model.zero_grad(set_to_none=True)
            for a in range(tr.accum):
                batch = to_device(torch.utils.data.default_collate([data[k] for k in next(plan)]), device)
                noise, t = noise_and_t(seed, i * tr.accum + a, tr.batch, batch["x0"].shape[1:], tr.t_mean, tr.t_std)
                gen, extra, _ = compute_losses(model, aux, batch, noise.to(device), t.to(device), text, blocks)
                ((gen if which == "gen" else extra) / tr.accum).backward()
            norms[which].append(grad_norm(params))
    model.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    gen, extra = float(np.mean(norms["gen"])), float(np.mean(norms["aux"]))
    if extra <= 0:
        raise RuntimeError("Auxiliary loss produced no LoRA gradient; check blocks, masks and features")
    return cfg.aux.grad_ratio * gen / extra, {"grad_gen": gen, "grad_aux": extra}
