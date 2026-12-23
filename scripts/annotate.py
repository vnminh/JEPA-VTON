"""Manual labels on validation images (needs a display, run locally). Progress is saved after every image.

    python scripts/annotate.py groups    # keys: 1 plain, 2 repeating pattern, 3 text or logo, b back
    python scripts/annotate.py points    # click person, then the same point on the garment, 8 times; s skips the image
"""

import _path  # noqa: F401
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from jepa_vton.config import load_config
from jepa_vton.data import make_split

GROUPS = {"1": "plain", "2": "pattern", "3": "text"}


def groups(root, names, path):
    done = {}
    if path.exists():
        with open(path) as f:
            done = {r["name"]: r["group"] for r in csv.DictReader(f)}
    state = {"i": next((i for i, n in enumerate(names) if n not in done), len(names))}
    fig, ax = plt.subplots(figsize=(6, 8))

    def show():
        if state["i"] >= len(names):
            return plt.close(fig)
        ax.clear()
        ax.imshow(Image.open(root / "cloth" / f"{names[state['i']]}.jpg"))
        ax.set_title(f"{state['i'] + 1}/{len(names)}  1 plain  2 pattern  3 text/logo  b back")
        ax.axis("off")
        fig.canvas.draw_idle()

    def key(ev):
        if ev.key == "b":
            state["i"] = max(state["i"] - 1, 0)
        elif ev.key in GROUPS:
            done[names[state["i"]]] = GROUPS[ev.key]
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows([("name", "group"), *done.items()])
            state["i"] += 1
        show()
    fig.canvas.mpl_connect("key_press_event", key)
    show()
    plt.show()


def points(root, names, path, count, per_image):
    done = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        if len(done) >= count:
            break
        if n in done:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 9))
        images = [Image.open(root / d / f"{n}.jpg") for d in ("image", "cloth")]
        for ax, im in zip(axes, images):
            ax.imshow(im)
            ax.axis("off")
        clicks, skip = [], []

        def click(ev):
            want = len(clicks) % 2
            if ev.inaxes is not axes[want]:
                return
            w, h = images[want].size
            clicks.append((ev.xdata / w, ev.ydata / h))
            axes[want].plot(ev.xdata, ev.ydata, "o", ms=6)
            axes[want].annotate(str(len(clicks) // 2 + 1 - want), (ev.xdata, ev.ydata), color="red")
            fig.suptitle(f"{len(done) + 1}/{count}: point {len(clicks) // 2 + 1}, click the {['person', 'garment'][len(clicks) % 2]}")
            fig.canvas.draw_idle()
            if len(clicks) == 2 * per_image:
                plt.close(fig)

        def key(ev):
            if ev.key == "s":
                skip.append(1)
                plt.close(fig)
        fig.canvas.mpl_connect("button_press_event", click)
        fig.canvas.mpl_connect("key_press_event", key)
        fig.suptitle(f"{len(done) + 1}/{count}: point 1, click the person (s: skip)")
        plt.show()
        if skip:
            continue
        if len(clicks) < 2 * per_image:
            break  # window closed: stop, finished images are already saved
        done[n] = [[*clicks[2 * j], *clicks[2 * j + 1]] for j in range(per_image)]
        path.write_text(json.dumps(done, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["groups", "points"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root")
    ap.add_argument("--out", default="annotations")
    args = ap.parse_args()
    cfg = load_config(args.config, [f"paths.data_root={args.data_root}"] if args.data_root else [])
    names, root, out = make_split(cfg)["val"], Path(cfg.paths.data_root) / "train", Path(args.out)
    out.mkdir(exist_ok=True)
    if args.mode == "groups":
        groups(root, names, out / "groups.csv")
    else:
        points(root, names, out / "points.json", 50, 8)


if __name__ == "__main__":
    main()
