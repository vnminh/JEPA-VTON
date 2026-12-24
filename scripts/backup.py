"""Mirror runs/ to a private Hugging Face repo, separate from training so a network error can never stop a run.

    python scripts/backup.py --repo USER/jepa-vton-runs --every 600     # loop
    python scripts/backup.py --repo USER/jepa-vton-runs                 # once
    python scripts/backup.py --repo USER/jepa-vton-runs --restore       # on a new machine, then train with --resume
"""

import _path  # noqa: F401
import argparse
import os
import shutil
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from jepa_vton.config import load_env

SKIP = {".tmp", ".png"}  # generated images travel as one tar per folder


def tar_images(runs):
    """Pack paired/ and unpaired/ once a run is scored (images.json is written last)."""
    for score in runs.glob("*/images.json"):
        for mode in ("paired", "unpaired"):
            src, dst = score.parent / mode, score.parent / f"{mode}.tar"
            if src.is_dir() and not dst.exists():
                with tarfile.open(dst.with_suffix(".tmp"), "w") as t:
                    t.add(src, mode)
                dst.with_suffix(".tmp").replace(dst)


def stage(roots, tmp):
    """Consistent snapshot: checkpoints are replaced atomically, so a hard link pins the version being uploaded."""
    for root in roots:
        for f in Path(root).rglob("*"):
            if not f.is_file() or f.suffix in SKIP:
                continue
            dst = tmp / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix in (".pt", ".tar"):
                os.link(f, dst)
            else:
                shutil.copy2(f, dst)


def push(api, repo, roots):
    tar_images(Path("runs"))
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        stage([r for r in roots if Path(r).exists()], Path(tmp))
        api.upload_folder(repo_id=repo, folder_path=tmp, commit_message=time.strftime("backup %Y-%m-%d %H:%M UTC", time.gmtime()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--every", type=int, default=0, help="seconds between backups, 0 = once")
    ap.add_argument("--roots", nargs="+", default=["runs", "logs"])
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()
    load_env()
    if args.restore:
        snapshot_download(args.repo, local_dir=".", allow_patterns=["runs/*"])
        for t in Path("runs").glob("*/*.tar"):
            with tarfile.open(t) as f:
                f.extractall(t.parent, filter="data")
        return
    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True)
    if not api.repo_info(args.repo).private:
        raise SystemExit(f"{args.repo} is public, refusing to upload")
    while True:
        try:
            push(api, args.repo, args.roots)
            print(time.strftime("%H:%M:%S"), "backup ok", flush=True)
        except Exception:
            traceback.print_exc()
            if not args.every:
                raise
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
