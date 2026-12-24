"""Train the try-on base or one branch.

    python train.py --variant base --out runs/base
    python train.py --variant D --init runs/base/last.pt --blocks runs/base/blocks.json --out runs/D_s1 \
        train.steps=4000 train.lr=1e-5
"""

import argparse
import json
import signal
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from jepa_vton.config import load_config, load_env
from jepa_vton.data import BatchPlan, TryOnData
from jepa_vton.flux import build_model, load_prompt, sample_noise
from jepa_vton.losses import beta_at
from jepa_vton.objective import (
    VARIANTS, AuxLoss, calibrate_lambda, compute_losses, load_blocks, noise_and_t, to_device,
)


@torch.no_grad()
def validate(model, data, text, cfg, device):
    """Generation loss on fixed images, noise and evenly spaced t."""
    n = min(cfg.train.val_samples, len(data))
    total = 0.0
    for s in range(0, n, cfg.train.batch):
        idx = list(range(s, min(s + cfg.train.batch, n)))
        batch = to_device(torch.utils.data.default_collate([data[i] for i in idx]), device)
        noise = sample_noise([cfg.eval.seed + i for i in idx], batch["x0"].shape[1:]).to(device)
        # Golden-ratio spread: consecutive images get distant noise levels.
        t = torch.tensor([((i * 0.6180339887) % 1) * 0.98 + 0.01 for i in idx], device=device)
        gen, _, _ = compute_losses(model, None, batch, noise, t, text)
        total += gen.item() * len(idx)
    return total / n


def save(path, model, aux, opt, step, args, cfg, lam):
    state = {"lora": model.lora_state(), "aux": aux.state_dict(), "opt": opt.state_dict(), "step": step,
             "variant": args.variant, "seed": cfg.train.seed, "lambda": lam, "cfg": json.loads(json.dumps(cfg))}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="checkpoint to branch from (LoRA only, fresh optimizer)")
    ap.add_argument("--blocks", help="blocks.json written by scripts/eval_attention.py --select")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config, args.overrides)
    tr = cfg.train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    out = Path(args.out)
    last = out / "last.pt"
    if last.exists() and not args.resume:
        raise SystemExit(f"{last} exists; pass --resume or choose another --out")
    if args.variant != "base" and not args.init:
        raise SystemExit("Branches need --init (the shared Step 2 checkpoint)")
    out.mkdir(parents=True, exist_ok=True)

    encoder, kind, shuffled = VARIANTS[args.variant]
    if kind and not args.blocks:
        raise SystemExit(f"Variant {args.variant} needs --blocks")
    blocks = load_blocks(args.blocks) if kind else ()
    data = TryOnData(cfg, "train", encoder, shuffled, pixels=kind == "leffa", limit=cfg.data.limit)
    val = TryOnData(cfg, "val")
    feat_dim = data[0]["z"].shape[-1] if encoder else None

    model = build_model(cfg, device)
    if cfg.model.compile:
        model.compile_blocks(keep=load_blocks(args.blocks) if args.blocks else ())
    text = load_prompt(cfg, device)
    aux = AuxLoss(cfg, args.variant, model.grid, feat_dim).to(device)
    lora, pred = model.lora_parameters(), list(aux.parameters())
    groups = [{"params": lora, "lr": tr.lr, "base": tr.lr}]
    if pred:
        groups.append({"params": pred, "lr": tr.predictor_lr, "base": tr.predictor_lr})
    opt = torch.optim.AdamW(groups, weight_decay=tr.weight_decay)

    start, lam = 0, 0.0
    log = open(out / "log.jsonl", "a", buffering=1)
    def write(**row):
        log.write(json.dumps(row) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    if last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        if (st["variant"], st["seed"]) != (args.variant, tr.seed):
            raise SystemExit("last.pt belongs to another variant or seed")
        model.load_lora(st["lora"]); aux.load_state_dict(st["aux"]); opt.load_state_dict(st["opt"])
        start, lam = st["step"], st["lambda"]
    else:
        if args.init:
            model.load_lora(torch.load(args.init, map_location="cpu", weights_only=False)["lora"])
        if kind:
            lam, info = calibrate_lambda(model, aux, data, text, blocks, cfg, device)
            write(event="calibrated", lam=lam, blocks=list(blocks), **info)
        (out / "config.json").write_text(json.dumps({**cfg, "args": vars(args)}, indent=1))
        write(event="start", lora_params=sum(p.numel() for p in lora), aux_params=sum(p.numel() for p in pred))
        write(step=0, val=validate(model, val, text, cfg, device))

    plan = BatchPlan(len(data), tr.batch, tr.seed, start * tr.accum, tr.steps * tr.accum)
    loader = iter(DataLoader(data, batch_sampler=plan, num_workers=cfg.data.workers, pin_memory=device.type == "cuda",
                             persistent_workers=cfg.data.workers > 0))
    # A stopped instance or a kill still leaves a checkpoint of the last finished step.
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    clock, since, saved, bad = time.time(), start, time.time(), 0
    for step in range(start, tr.steps):
        for g in opt.param_groups:
            g["lr"] = g["base"] * min(1.0, (step + 1) / max(tr.warmup, 1))
        beta = beta_at(step, tr.steps, cfg.aux.beta_max, cfg.aux.beta_start, cfg.aux.beta_end)
        opt.zero_grad(set_to_none=True)
        logs = {}
        for a in range(tr.accum):
            batch = to_device(next(loader), device)
            noise, t = noise_and_t(tr.seed, step * tr.accum + a, tr.batch, batch["x0"].shape[1:], tr.t_mean, tr.t_std)
            gen, extra, info = compute_losses(model, aux, batch, noise.to(device), t.to(device), text, blocks, beta)
            loss = gen if extra is None else gen + lam * extra
            (loss / tr.accum).backward()
            for k, v in {"gen": gen, **({} if extra is None else {"aux": extra}), **info}.items():
                logs[k] = logs.get(k, 0.0) + v.detach() / tr.accum
        # Clipped separately: the predictor must not change the step size of the LoRA.
        norm = torch.nn.utils.clip_grad_norm_(lora, tr.clip)
        if pred:
            torch.nn.utils.clip_grad_norm_(pred, tr.clip)
        done = step + 1
        if torch.isfinite(norm):
            opt.step()
            bad = 0
        else:  # one bad batch is skipped; a diverged run is not worth paying for
            bad += 1
            write(step=done, event="skipped non-finite gradient")
            if bad >= 10:
                raise RuntimeError(f"10 non-finite gradients in a row at step {done}")
        if done % tr.log_every == 0 or done == tr.steps:
            row = {k: float(v) for k, v in logs.items()}
            if device.type == "cuda":
                row["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
            write(step=done, **row, beta=beta, grad=float(norm), sec_per_step=(time.time() - clock) / (done - since))
            clock, since = time.time(), done
        if done % tr.val_every == 0 or done == tr.steps:
            write(step=done, val=validate(model, val, text, cfg, device))
            clock, since = time.time(), done
        if done == tr.steps or stop or (bad == 0 and time.time() - saved > 60 * tr.save_minutes):
            save(last, model, aux, opt, done, args, cfg, lam)
            clock, since, saved = time.time(), done, time.time()
            if stop:
                write(step=done, event="stopped by signal")
                raise SystemExit(143)
    log.close()


if __name__ == "__main__":
    main()
