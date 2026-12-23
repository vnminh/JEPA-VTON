"""Frozen dense feature encoders on the DiT token grid (patch 16)."""

import sys
from pathlib import Path

import torch

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VJEPA_URL = "https://dl.fbaipublicfiles.com/vjepa2/{}.pt"
VJEPA_FILES = {"vit_base": "vjepa2_1_vitb_dist_vitG_384", "vit_large": "vjepa2_1_vitl_dist_vitG_384"}


def load_vjepa(cfg, device):
    """
    Loads the encoder directly: upstream hubconf points its base URL at localhost and also builds the predictor.
    """
    repo = Path(cfg.paths.vjepa_repo).resolve()
    if not repo.exists():
        raise FileNotFoundError(f"{repo} missing, run: bash scripts/setup.sh")
    sys.path.insert(0, str(repo))
    from app.vjepa_2_1.models import vision_transformer as vit

    name = cfg.encoders.vjepa
    model = vit.__dict__[name](
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
        wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
        n_output_distillation=1,
    )
    path = Path(cfg.paths.weights) / f"{VJEPA_FILES[name]}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(VJEPA_URL.format(VJEPA_FILES[name]), str(path))
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["ema_encoder"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval().requires_grad_(False)
    return lambda x: model(x.unsqueeze(2))  # T=1 selects the image patch embedding


def load_dino(cfg, device):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(cfg.encoders.dino).to(device).eval().requires_grad_(False)
    skip = 1 + model.config.num_register_tokens
    return lambda x: model(pixel_values=x).last_hidden_state[:, skip:]


class Encoder:
    """Images in [-1, 1] -> features [B, N, D] in row-major token order."""

    def __init__(self, name, cfg, device):
        self.fn = {"vjepa": load_vjepa, "dino": load_dino}[name](cfg, device)
        self.device = device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):
        x = ((x.to(self.device) + 1) / 2 - self.mean) / self.std
        with torch.autocast(self.device.type, torch.bfloat16):
            f = self.fn(x)
        n = x.shape[-2] // 16 * (x.shape[-1] // 16)
        if f.shape[1] != n:
            raise RuntimeError(f"Encoder returned {f.shape[1]} tokens, the DiT grid has {n}")
        return f.float()


