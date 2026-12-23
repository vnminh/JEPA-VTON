"""Step 1: do the losses pull a free attention map to the right place on TPS-warped garments? No DiT involved.

    python scripts/step1_toy.py --n 200 --out runs/step1
"""

import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from jepa_vton import losses as L
from jepa_vton.config import load_config, load_env
from jepa_vton.data import load_cloth_mask, load_image, make_split
from jepa_vton.encoders import Encoder
from jepa_vton.flux import token_grid
from jepa_vton.tps import random_warp, token_targets, warp_image


def report(attn, target, valid, grid, radius):
    c = L.grid_coords(*grid, device=attn.device)
    near = torch.cdist(target, c.expand(len(target), -1, -1)) <= radius
    hit = near.gather(2, attn.argmax(-1, keepdim=True)).squeeze(-1)
    return {"pck": L.masked_mean(hit.float(), valid).item(), "mass": L.masked_mean((attn * near).sum(-1), valid).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="runs/step1")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--predictor-lr", type=float, default=1e-3)
    ap.add_argument("--encoders", nargs="+", default=["vjepa", "dino"])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid, radius = token_grid(cfg), cfg.eval.pck_tokens
    names = make_split(cfg)["train"][:args.n]

    garments, warped, target, valid = [], [], [], []
    for i, n in enumerate(names):
        g, m = load_image(cfg, "garment", n), load_cloth_mask(cfg, n)
        f = random_warp(i)
        yx, inside = token_targets(f, grid)
        garments.append(g)
        warped.append(warp_image(g, f))
        target.append(yx)
        valid.append(inside & (F.avg_pool2d(warp_image(m, f), 16) > 0.5).flatten())
    target, valid = torch.stack(target).to(device), torch.stack(valid).to(device)

    results = {}
    for name in args.encoders:
        enc = Encoder(name, cfg, device)
        run = lambda xs: torch.cat([enc(torch.stack(xs[i:i + args.batch])) for i in range(0, len(xs), args.batch)])
        z_all, s_all = run(garments), run(warped)
        del enc
        for centered in (False, True):
            z, s = (z_all - z_all.mean((0, 1)), s_all - s_all.mean((0, 1))) if centered else (z_all, s_all)
            key = f"{name}{'+center' if centered else ''}"
            zn, sn = F.normalize(z, dim=-1), F.normalize(s, dim=-1)
            nn_attn = torch.cat([F.one_hot((a @ b.T).argmax(-1), b.shape[0])[None].float() for a, b in zip(sn, zn)])
            bg = torch.stack([(a @ a.T).mean() for a in zn]).mean().item()
            results[f"{key}/nearest-neighbour"] = {**report(nn_attn, target, valid, grid, radius), "mean_cos": bg}

            settings = [("coral", None, False)]
            settings += [("route", b, p) for p in (False, True) for b in ("0", "0.5", "1", "ramp")]
            for kind, beta_name, use_pred in settings:
                rows, first = [], []
                for i in range(0, len(names), args.batch):
                    zb, sb, tb, vb = (x[i:i + args.batch] for x in (z, s, target, valid))
                    torch.manual_seed(i)
                    logits = (0.01 * torch.randn(len(zb), sb.shape[1], zb.shape[1], device=device)).requires_grad_()
                    groups = [{"params": [logits], "lr": args.lr}]
                    pred = None
                    if use_pred:
                        pred = L.Predictor(z.shape[-1], L.COND_DIM, cfg.aux.predictor_width).to(device)
                        groups.append({"params": pred.parameters(), "lr": args.predictor_lr})
                    # No pose or noise level here: position is the only condition.
                    e = L.predictor_condition(torch.zeros(len(zb), sb.shape[1], L.POSE_DIM, device=device),
                                              torch.zeros(len(zb), device=device), grid)
                    opt = torch.optim.Adam(groups)
                    first.append(report(logits.softmax(-1).detach(), tb, vb, grid, radius))
                    for step in range(args.steps):
                        attn = logits.softmax(-1)
                        if kind == "coral":
                            loss, _ = L.coral_loss(attn, zb, sb, vb, grid)
                        else:
                            beta = L.beta_at(step, args.steps) if beta_name == "ramp" else float(beta_name)
                            loss, _ = L.route_loss(attn, zb, sb, e, vb, pred, beta)
                        opt.zero_grad()
                        (loss * len(zb)).backward()
                        opt.step()
                    rows.append(report(logits.softmax(-1).detach(), tb, vb, grid, radius))
                mean = lambda rs: {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]}
                tag = kind if kind == "coral" else f"route beta={beta_name} {'pred' if use_pred else 'nopred'}"
                results[f"{key}/{tag}"] = {**mean(rows), "init_pck": mean(first)["pck"]}
                print(f"{key:14s} {tag:28s} {results[f'{key}/{tag}']}", flush=True)
            print(key, "nearest neighbour", results[f"{key}/nearest-neighbour"], flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "step1.json").write_text(json.dumps(results, indent=1))
    lines = ["| Setting | PCK@2 | Mass within 2 tokens | Init PCK |", "| --- | --- | --- | --- |"]
    for k, r in results.items():
        lines.append(f"| {k} | {r['pck']:.1%} | {r['mass']:.1%} | {r.get('init_pck', float('nan')):.1%} |")
    (out / "step1.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
