"""Generate validation images and score them.

    python scripts/eval_images.py --run runs/D_s1            # LPIPS/SSIM in the garment region, paired/unpaired KID
"""

import _path  # noqa: F401
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from tqdm import tqdm

from jepa_vton.config import load_config, load_env
from jepa_vton.data import TryOnData, load_image, load_mask
from jepa_vton.flux import VAE, build_model, generate, load_prompt
from jepa_vton.losses import masked_mean


def to_uint8(x):
    return ((x + 1) * 127.5).round().clamp(0, 255).byte()


def load_png(path):
    return torch.from_numpy(np.array(Image.open(path))).permute(2, 0, 1)


def generate_all(cfg, args, run, val, count, device):
    todo = [(mode, i) for mode, n in count.items() for i in range(n)
            if not (run / mode / f"{val.names[i]}.png").exists()]
    if not todo:
        return
    model = build_model(cfg, device).eval()
    model.load_lora(torch.load(run / "last.pt", map_location="cpu", weights_only=False)["lora"])
    if cfg.model.compile:
        model.compile_blocks()
    text, vae = load_prompt(cfg, device), VAE(cfg.model.repo, device)
    for mode in ("paired", "unpaired"):
        (run / mode).mkdir(exist_ok=True)
        idx = [i for m, i in todo if m == mode]
        for s in tqdm(range(0, len(idx), args.batch), desc=mode):
            part = idx[s:s + args.batch]
            cond = torch.stack([val[i]["cond"] for i in part])
            if mode == "unpaired":  # garment of the next validation pair
                cond[:, -1] = torch.stack([val[(i + 1) % len(val)]["cond"][-1] for i in part])
            x = generate(model, cond.to(device), text, [cfg.eval.seed + i for i in part], cfg.eval.sample_steps)
            for i, im in zip(part, to_uint8(vae.decode(x, model.grid)).cpu()):
                path = run / mode / f"{val.names[i]}.png"
                tmp = path.with_suffix(".tmp")
                Image.fromarray(im.permute(1, 2, 0).numpy()).save(tmp, format="PNG")
                tmp.replace(path)
    del model, vae
    torch.cuda.empty_cache()


@torch.no_grad()
def score(cfg, run, val, count, device):
    import lpips
    from torchmetrics.image.kid import KernelInceptionDistance

    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device)
    kids = {m: KernelInceptionDistance(subsets=100, subset_size=min(100, n // 2)).to(device)
            for m, n in count.items() if n >= 4}
    n = count["paired"]
    rows = []
    for i in tqdm(range(max(count.values())), desc="score"):
        name = val.names[i]
        real, m = load_image(cfg, "person", name)[None].to(device), load_mask(cfg, name)[None].to(device)
        for mode, kid in kids.items():
            if i >= count[mode]:
                continue
            fake = load_png(run / mode / f"{name}.png")[None].to(device)
            kid.update(to_uint8(real), real=True)
            kid.update(fake, real=False)
            if mode == "paired" and m.sum() > 0:
                # Outside the garment both images are identical, so nothing leaks in through receptive fields.
                x = (fake.float() / 127.5 - 1) * m + real * (1 - m)
                _, smap = ssim((x + 1) / 2, (real + 1) / 2, data_range=1.0, return_full_image=True)
                rows.append({"name": name, "lpips": masked_mean(net(x, real), m).item(),
                             "ssim": masked_mean(smap.mean(1, keepdim=True), m).item()})
    result = {"n": n, "n_unpaired": count["unpaired"], "lpips": float(np.mean([r["lpips"] for r in rows])),
              "ssim": float(np.mean([r["ssim"] for r in rows]))}
    for mode, kid in kids.items():
        torch.manual_seed(0)  # same subsets for every run
        mean, std = kid.compute()
        result[f"kid_{mode}"], result[f"kid_{mode}_std"] = mean.item(), std.item()
    return result, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--unpaired", type=int, help="number of unpaired images, default: same as --n, 0 to skip")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, val = Path(args.run), TryOnData(cfg, "val")
    count = {"paired": min(args.n, len(val)),
             "unpaired": min(args.n if args.unpaired is None else args.unpaired, len(val))}
    generate_all(cfg, args, run, val, count, device)
    result, rows = score(cfg, run, val, count, device)
    (run / "images.json").write_text(json.dumps(result, indent=1))
    with open(run / "images.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["name", "lpips", "ssim"])
        w.writeheader()
        w.writerows(rows)
    print(result)


if __name__ == "__main__":
    main()
