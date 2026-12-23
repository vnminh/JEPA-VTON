"""VITON-HD train split, on-disk cache and a sampler that is identical for every variant with the same seed."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

GARMENT_LABELS = (5, 6, 7)  # upper-clothes, dress, coat in image-parse-v3
FOLDERS = {"person": "image", "agnostic": "agnostic-v3.2", "pose": "image-densepose", "garment": "cloth"}


def make_split(cfg):
    """All 11,647 training names; validation is carved out of train, the test split is never read."""
    names = sorted(p.stem for p in (Path(cfg.paths.data_root) / "train" / "image").glob("*.jpg"))
    random.Random(cfg.data.split_seed).shuffle(names)
    if len(names) <= cfg.data.n_val:
        raise ValueError(f"Only {len(names)} training images under {cfg.paths.data_root}")
    return {"train": names[cfg.data.n_val:], "val": names[:cfg.data.n_val]}


def load_image(cfg, kind, name):
    path = Path(cfg.paths.data_root) / "train" / FOLDERS[kind] / f"{name}.jpg"
    im = Image.open(path).convert("RGB").resize((cfg.data.width, cfg.data.height), Image.LANCZOS)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1


def load_mask(cfg, name):
    """Garment region on the person (Omega), [1, H, W] in {0, 1}."""
    im = Image.open(Path(cfg.paths.data_root) / "train" / "image-parse-v3" / f"{name}.png")
    im = im.resize((cfg.data.width, cfg.data.height), Image.NEAREST)
    return torch.from_numpy(np.isin(np.array(im), GARMENT_LABELS)).float()[None]


def load_cloth_mask(cfg, name):
    im = Image.open(Path(cfg.paths.data_root) / "train" / "cloth-mask" / f"{name}.jpg").convert("L")
    im = im.resize((cfg.data.width, cfg.data.height), Image.BILINEAR)
    return (torch.from_numpy(np.array(im)) > 127).float()[None]


def token_mask(mask):
    """[..., 1, H, W] -> [..., N]: a token counts when more than half of it is garment."""
    return (F.avg_pool2d(mask, 16) > 0.5).flatten(-3)


class Cache:
    """Memory-mapped arrays written by scripts/precompute.py."""

    def __init__(self, cfg, split):
        self.dir = Path(cfg.paths.cache) / split
        self.names = json.loads((self.dir / "names.json").read_text())

    def open(self, name):
        path = self.dir / f"{name}.npy"
        if not (self.dir / f"{name}.done").exists():
            raise FileNotFoundError(f"{path} missing or incomplete, run scripts/precompute.py")
        return np.load(path, mmap_mode="r")


class TryOnData(Dataset):
    """Items are addressed by (index, other): `other` is the person used as target by the shuffled control X."""

    def __init__(self, cfg, split, encoder=None, shuffled=False, pixels=False, limit=0):
        self.cfg, self.pixels, self.shuffled = cfg, pixels, shuffled
        cache = Cache(cfg, split)
        self.names = cache.names[:limit or None]
        self.lat = {k: cache.open(f"latent_{k}") for k in FOLDERS}
        self.mask = cache.open("mask")
        self.feat = {k: cache.open(f"{encoder}_{k}") for k in ("person", "garment")} if encoder else {}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        i, other = key if isinstance(key, tuple) else (key, key)
        get = lambda a, j: torch.from_numpy(np.array(a[j])).float()
        out = {
            "index": i,
            "x0": get(self.lat["person"], i),
            "cond": torch.stack([get(self.lat[k], i) for k in ("agnostic", "pose", "garment")]),
            "mask": torch.from_numpy(np.array(self.mask[i])),
        }
        if self.feat:
            out["s"] = get(self.feat["person"], other if self.shuffled else i)
            out["z"] = get(self.feat["garment"], i)
        if self.pixels:
            n = self.names[i]
            out["person_px"], out["garment_px"] = load_image(self.cfg, "person", n), load_image(self.cfg, "garment", n)
            out["mask_px"] = load_mask(self.cfg, n)
        return out


class BatchPlan:
    """Batch sampler: micro-batch m is a pure function of (seed, m), so runs can resume and variants stay paired."""

    def __init__(self, n, batch, seed, start, stop):
        if n < 2:
            raise ValueError("Need at least 2 training pairs")
        self.n, self.batch, self.seed, self.start, self.stop = n, batch, seed, start, stop

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        epoch, perm, shift = -1, None, None
        for m in range(self.start, self.stop):
            keys = []
            for j in range(m * self.batch, (m + 1) * self.batch):
                e, r = divmod(j, self.n)
                if e != epoch:
                    g = np.random.default_rng([self.seed, e])
                    epoch, perm, shift = e, g.permutation(self.n), g.integers(1, self.n, self.n)
                i = int(perm[r])
                keys.append((i, int((i + shift[r]) % self.n)))
            yield keys
