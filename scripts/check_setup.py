"""Step 0 on the real model: token grids, gradient flow, seconds per step and VRAM for R0 and D.

    python scripts/check_setup.py --steps 100
"""

import _path  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import torch

from jepa_vton.config import load_config, load_env
from jepa_vton.data import BatchPlan, TryOnData
from jepa_vton.flux import build_model, load_prompt
from jepa_vton.objective import VARIANTS, AuxLoss, compute_losses, grad_norm, noise_and_t, to_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--variants", nargs="+", default=["R0", "D"], choices=VARIANTS)
    ap.add_argument("--out", default="runs/step0.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, text = build_model(cfg, device), load_prompt(cfg, device)
    lora = model.lora_parameters()
    blocks = tuple(range(model.n_blocks))[-3:]  # any three blocks: the last ones are the most expensive to back-propagate
    print(f"grid {model.grid}, {model.n_tok} tokens per image, {model.n_blocks} blocks, "
          f"{sum(p.numel() for p in lora) / 1e6:.1f}M LoRA parameters")
    if cfg.model.compile:
        model.compile_blocks(keep=blocks)
    report = {}
    for v in args.variants:
        enc, kind, shuffled = VARIANTS[v]
        data = TryOnData(cfg, "train", enc, shuffled, pixels=kind == "leffa")
        item = data[0]
        for name in ("x0", "s", "z"):
            if name in item and item[name].shape[0] != model.n_tok:
                raise SystemExit(f"{name} has {item[name].shape[0]} tokens, the DiT grid has {model.n_tok}")
        aux = AuxLoss(cfg, v, model.grid, item["z"].shape[-1] if enc else None).to(device)
        opt = torch.optim.AdamW([*lora, *aux.parameters()], lr=0.0)  # lr 0: timing only, weights stay put
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        plan, n = iter(BatchPlan(len(data), cfg.train.batch, 0, 0, args.steps)), 0
        for step, keys in enumerate(plan):
            if step == min(5, args.steps - 1):
                start, n = time.time(), 0
            batch = to_device(torch.utils.data.default_collate([data[k] for k in keys]), device)
            noise, t = noise_and_t(0, step, cfg.train.batch, batch["x0"].shape[1:], 0.0, 1.0)
            t = t.clamp(max=0.5) if step == 0 else t  # make sure the auxiliary loss is active in the gradient check
            gen, extra, _ = compute_losses(model, aux, batch, noise.to(device), t.to(device), text, blocks, 0.5)
            if step == 0:
                if extra is not None:
                    extra.backward()  # own forward pass below: compiled blocks do not support retain_graph
                    report[f"{v}_aux_grad"] = {"lora": grad_norm(lora), "predictor": grad_norm(aux.parameters())}
                    opt.zero_grad(set_to_none=True)
                    gen, extra, _ = compute_losses(model, aux, batch, noise.to(device), t.to(device), text, blocks, 0.5)
                frozen = [k for k, p in model.named_parameters() if p.grad is not None and "lora_" not in k]
                assert not frozen, f"frozen parameters received gradients: {frozen[:3]}"
            (gen if extra is None else gen + extra).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            n += 1
        report[v] = {"sec_per_step": (time.time() - start) / n, "batch": cfg.train.batch,
                     "vram_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None}
        print(v, report[v], report.get(f"{v}_aux_grad", ""))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
