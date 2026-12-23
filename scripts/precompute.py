"""Cache prompt embedding, VAE latents, garment masks and encoder features. Finished arrays are skipped.

    python scripts/precompute.py --what prompt latents vjepa dino
Disk for the full set: ~9 GB of latents and ~34 GB of features per encoder.
"""

import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from jepa_vton.config import load_config, load_env
from jepa_vton.data import FOLDERS, load_image, load_mask, make_split, token_mask
from jepa_vton.encoders import Encoder
from jepa_vton.flux import VAE, encode_prompt


class Images(Dataset):
    def __init__(self, cfg, names, kind):
        self.cfg, self.names, self.kind = cfg, names, kind

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.kind == "mask":
            return token_mask(load_mask(self.cfg, self.names[i]))
        return load_image(self.cfg, self.kind, self.names[i])


def write(directory, name, cfg, names, kind, fn, batch, dtype, mean=False):
    done = directory / f"{name}.done"
    if done.exists():
        return
    arr, pos, total = None, 0, 0.0
    loader = DataLoader(Images(cfg, names, kind), batch_size=batch, num_workers=cfg.data.workers)
    for x in tqdm(loader, desc=f"{directory.name}/{name}", mininterval=10):
        y = fn(x)
        if not torch.isfinite(y.float()).all():
            raise RuntimeError(f"Non-finite values in {name}")
        if mean:
            total = total + y.double().mean(1).sum(0)
        y = y.cpu().numpy().astype(dtype)
        if arr is None:
            arr = np.lib.format.open_memmap(directory / f"{name}.npy", "w+", dtype, (len(names), *y.shape[1:]))
        arr[pos:pos + len(y)] = y
        pos += len(y)
    arr.flush()
    if mean:
        np.save(directory / f"{name}_mean.npy", (total / len(names)).float().cpu().numpy())
        (directory / f"{name}_mean.done").touch()
    done.touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--what", nargs="+", default=["prompt", "latents", "vjepa", "dino"],
                    choices=["prompt", "latents", "vjepa", "dino"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--vae-dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg.paths.cache)
    split = make_split(cfg)
    for s, names in split.items():
        (root / s).mkdir(parents=True, exist_ok=True)
        path = root / s / "names.json"
        if path.exists() and json.loads(path.read_text()) != names:
            raise SystemExit(f"{path} was written for another split; use a new paths.cache")
        path.write_text(json.dumps(names))

    if "prompt" in args.what and not (root / "prompt.pt").exists():
        torch.save({"prompt": cfg.model.prompt, "text_len": cfg.model.text_len, "tiny": cfg.model.tiny,
                    "embeds": encode_prompt(cfg, device)}, root / "prompt.pt")
        torch.cuda.empty_cache()
    if "latents" in args.what:
        vae = VAE(cfg.model.repo, device, getattr(torch, args.vae_dtype))
        for s, names in split.items():
            write(root / s, "mask", cfg, names, "mask", lambda x: x, args.batch, bool)
            for kind in FOLDERS:
                write(root / s, f"latent_{kind}", cfg, names, kind, vae.encode, args.batch, np.float16)
        del vae
    for name in ("vjepa", "dino"):
        if name in args.what:  # validation never needs features: metrics must not use either encoder
            enc = Encoder(name, cfg, device)
            for kind in ("person", "garment"):
                write(root / "train", f"{name}_{kind}", cfg, split["train"], kind, enc, args.batch, np.float16, mean=True)
            del enc


if __name__ == "__main__":
    main()
