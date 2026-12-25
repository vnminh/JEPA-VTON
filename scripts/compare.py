"""Collect runs/<variant>_s<seed>/ into one table, with a paired bootstrap of LPIPS against R0 of the same seed.

    python scripts/compare.py --runs runs --labels annotations/groups.csv --blind 20
"""

import _path  # noqa: F401
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

ORDER = ["R0", "A", "D", "D5", "B", "C", "X", "L"]


def read_scores(run):
    with open(run / "images.csv") as f:
        return {r["name"]: float(r["lpips"]) for r in csv.DictReader(f)}


def bootstrap(a, b, n=5000):
    """Relative LPIPS change of a against b on the same images, with a 95% interval."""
    idx = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1) - 1
    return a.mean() / b.mean() - 1, *np.percentile(r, [2.5, 97.5])


def blind_sheets(cfg_path, runs, labels, per_group, out):
    """Side-by-side sheets in a random order per image; the key is stored separately."""
    from PIL import Image
    from jepa_vton.config import load_config
    root = Path(load_config(cfg_path).paths.data_root) / "train"
    out.mkdir(parents=True, exist_ok=True)
    rng, key = random.Random(0), {}
    groups = {}
    for name, g in labels.items():
        if all((r / "paired" / f"{name}.png").exists() for r in runs.values()):
            groups.setdefault(g, []).append(name)
    for g, names in groups.items():
        for name in rng.sample(sorted(names), min(per_group, len(names))):
            order = list(runs)
            rng.shuffle(order)
            paths = [root / "cloth" / f"{name}.jpg", root / "image" / f"{name}.jpg"]
            paths += [runs[k] / "paired" / f"{name}.png" for k in order]
            sheet = Image.new("RGB", (384 * len(paths), 512))
            for j, p in enumerate(paths):
                sheet.paste(Image.open(p).convert("RGB").resize((384, 512)), (384 * j, 0))
            sheet.save(out / f"{g}_{name}.jpg", quality=95)
            key[f"{g}_{name}"] = order
    (out / "key.json").write_text(json.dumps(key, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--labels", help="CSV name,group from scripts/annotate.py groups")
    ap.add_argument("--blind", type=int, default=0, help="images per garment group for the blind visual check")
    args = ap.parse_args()

    runs = {}
    for d in Path(args.runs).iterdir():
        m = re.fullmatch(r"(R0|D5|[ABCDXL])_s(\d+)", d.name)
        if m and (d / "images.json").exists() and (d / "pck.json").exists():
            runs[m[1], int(m[2])] = d
    labels = {}
    if args.labels:
        with open(args.labels) as f:
            labels = {r["name"]: r["group"] for r in csv.DictReader(f)}

    lines = ["| Run | Seed | PCK synthetic | PCK real | LPIPS | SSIM | KID paired | KID unpaired | dPCK vs R0 | dLPIPS vs R0 (95% CI) |",
             "| " + " | ".join(["---"] * 10) + " |"]
    details, passed = [], {}
    for (v, s), d in sorted(runs.items(), key=lambda x: (x[0][1], ORDER.index(x[0][0]))):
        im, pck = json.loads((d / "images.json").read_text()), json.loads((d / "pck.json").read_text())
        real = json.loads((d / "pck_real.json").read_text())["pck"] if (d / "pck_real.json").exists() else None
        delta = ci = ""
        ref = runs.get(("R0", s))
        if ref and v != "R0":
            dp = pck["pck"] - json.loads((ref / "pck.json").read_text())["pck"]
            a, b = read_scores(d), read_scores(ref)
            names = sorted(a.keys() & b.keys())
            for g in [None, *sorted(set(labels.values()))]:
                pick = [n for n in names if g is None or labels.get(n) == g]
                if not pick:
                    continue
                r, lo, hi = bootstrap(np.array([a[n] for n in pick]), np.array([b[n] for n in pick]))
                text = f"{r:+.1%} [{lo:+.1%}, {hi:+.1%}]"
                if g is None:
                    ci, delta = text, f"{100 * dp:+.1f} pt"
                    passed.setdefault(v, {})[s] = bool(dp >= 0.05 and r <= -0.02)
                else:
                    details.append(f"| {v} | {s} | {g} | {len(pick)} | {text} |")
        lines.append(f"| {v} | {s} | {pck['pck']:.1%} | {'' if real is None else f'{real:.1%}'} | {im['lpips']:.4f} | "
                     f"{im['ssim']:.4f} | {im['kid_paired']:.5f} | {im.get('kid_unpaired', float('nan')):.5f} | {delta} | {ci} |")
    if details:
        lines += ["", "LPIPS change per garment group", "", "| Run | Seed | Group | n | dLPIPS (95% CI) |",
                  "| --- | --- | --- | --- | --- |", *details]
    lines += ["", "Threshold of section 6 (PCK +5 points and LPIPS -2% against R0), per seed:", ""]
    lines += [f"- {v}: " + ", ".join(f"seed {s} {'met' if ok else 'not met'}" for s, ok in sorted(r.items()))
              for v, r in passed.items()]
    text = "\n".join(lines) + "\n"
    (Path(args.runs) / "results.md").write_text(text)
    print(text)
    if args.blind:
        if not labels:
            raise SystemExit("--blind needs --labels")
        first = {v: d for (v, s), d in runs.items() if s == 1}
        blind_sheets(args.config, first, labels, args.blind, Path(args.runs) / "blind")


if __name__ == "__main__":
    main()
