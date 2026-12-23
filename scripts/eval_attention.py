"""Synthetic PCK: how often attention points within 2 tokens of the true garment position.

    python scripts/eval_attention.py --ckpt runs/base/last.pt --select 3 --out runs/base/blocks.json   # Step 2
    python scripts/eval_attention.py --ckpt runs/D_s1/last.pt --blocks runs/base/blocks.json --out runs/D_s1/pck.json
    ... --real annotations/points.json                                                                 # real PCK

Block selection uses other validation images than the reported metric.
"""

import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jepa_vton import losses as L
from jepa_vton.config import load_config, load_env
from jepa_vton.data import TryOnData, load_cloth_mask, load_image, load_mask
from jepa_vton.flux import VAE, build_model, load_prompt, sample_noise
from jepa_vton.tps import composite


def synthetic_samples(cfg, val, vae, start, count):
    """Yields (validation index, latent of the composited person, targets, valid)."""
    found, i = 0, start
    while found < count and i < len(val):
        n = val.names[i]
        out = composite(load_image(cfg, "person", n), load_mask(cfg, n), load_image(cfg, "garment", n),
                        load_cloth_mask(cfg, n), seed=i)
        if out is not None:
            found += 1
            yield i, vae.encode(out[0][None])[0], out[1], out[2]
        i += 1
    if found < count:
        print(f"warning: only {found} of {count} synthetic samples available")


def real_samples(cfg, val, grid, path):
    """Annotated points on real pairs: {name: [[px, py, gx, gy], ...]} in relative image coordinates."""
    h, w = grid
    for name, points in json.loads(Path(path).read_text()).items():
        i = val.names.index(name)
        yx, valid = torch.zeros(h * w, 2), torch.zeros(h * w, dtype=torch.bool)
        for px, py, gx, gy in points:
            j = min(int(py * h), h - 1) * w + min(int(px * w), w - 1)
            yx[j], valid[j] = torch.tensor([gy * h - 0.5, gx * w - 0.5]), True
        yield i, val[i]["x0"], yx, valid


@torch.no_grad()
def attention_pck(model, val, text, samples, t, radius, seed, device):
    """Returns PCK per sample and block, [S, n_blocks]."""
    coords = L.grid_coords(*model.grid, device=device)
    rows = []
    for i, x0, yx, valid in samples:
        x0, yx, valid = x0[None].to(device), yx.to(device), valid.to(device)
        noise = sample_noise([seed + i], x0.shape[1:]).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            _, qk = model((1 - t) * x0 + t * noise, val[i]["cond"][None].to(device),
                          torch.tensor([t], device=device), text, capture=range(model.n_blocks))
        rows.append([
            ((coords[L.attention_map(*qk[b])[0].argmax(-1)] - yx).norm(dim=-1) <= radius)[valid].float().mean().item()
            for b in range(model.n_blocks)
        ])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", help="omit to measure the untrained model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--select", type=int, default=0, help="choose this many blocks and write them")
    ap.add_argument("--select-n", type=int, default=200)
    ap.add_argument("--blocks")
    ap.add_argument("--real", help="annotation file from scripts/annotate.py points")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device).eval()
    if args.ckpt:
        model.load_lora(torch.load(args.ckpt, map_location="cpu", weights_only=False)["lora"])
    text, val = load_prompt(cfg, device), TryOnData(cfg, "val")

    if args.real:
        samples = real_samples(cfg, val, model.grid, args.real)
    else:
        # Metric images come from the front of the validation list, selection images from the back.
        start, count = (max(len(val) - 2 * args.select_n, 0), args.select_n) if args.select else (0, args.n)
        samples = synthetic_samples(cfg, val, VAE(cfg.model.repo, device), start, count)
    rows = attention_pck(model, val, text, samples, cfg.eval.t, cfg.eval.pck_tokens, cfg.eval.seed, device)
    per_block = rows.mean(0)
    result = {"n": len(rows), "per_block": per_block.tolist(), "all_blocks": float(per_block.mean())}
    if args.select:
        result["blocks"] = sorted(np.argsort(-per_block)[:args.select].tolist())
    elif args.blocks:
        result["blocks"] = json.loads(Path(args.blocks).read_text())["blocks"]
    if "blocks" in result:
        chosen = rows[:, result["blocks"]].mean(1)
        result["pck"], result["per_sample"] = float(chosen.mean()), chosen.tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "per_sample"})


if __name__ == "__main__":
    main()
