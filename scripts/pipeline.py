"""Unattended run of the plan inside a time budget. Safe to kill and start again: finished stages are skipped and
training continues from its last checkpoint. To use more budget later, run it again with a new --hours.

    python scripts/pipeline.py --hours 17 --base-steps 5000 --branch-steps 2000 --set model.gradient_checkpointing=false
"""

import _path  # noqa: F401
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
STATE = Path("runs/pipeline.json")
child, stopping = None, False
PRESETS = {"D5": ("D", ["aux.grad_ratio=0.5"])}  # D with a 5 times stronger auxiliary loss


def say(text):
    print(time.strftime("[%m-%d %H:%M:%S]", time.gmtime()), text, flush=True)


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"seconds": {}}


def record(name, seconds):
    s = load()
    s["seconds"][name] = s["seconds"].get(name, 0) + seconds
    s.setdefault("done", []).append(name)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(STATE)


def run(name, cmd, retries=5):
    """True when the stage finished. Every attempt appends to logs/NAME.log."""
    global child
    if name in load().get("done", []):
        return True
    start = time.time()
    for attempt in range(1, retries + 1):
        say(f"{name}: attempt {attempt}")
        with open(f"logs/{name}.log", "a") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait()
        if stopping:
            say(f"{name}: stopped, run the same command to continue")
            raise SystemExit(143)
        if code == 0:
            record(name, time.time() - start)
            say(f"{name}: done in {(time.time() - start) / 60:.1f} min")
            return True
        tail = Path(f"logs/{name}.log").read_text(errors="replace").strip().splitlines()[-1:]
        say(f"{name}: exit code {code}: {tail}")
        time.sleep(min(20 * attempt, 60))  # lets GPU memory drain, or a network problem pass
    say(f"{name}: FAILED after {retries} attempts")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, required=True, help="no stage starts if it is expected to end after this")
    ap.add_argument("--base-steps", type=int, required=True)
    ap.add_argument("--branch-steps", type=int, required=True)
    ap.add_argument("--n", type=int, default=1000, help="paired validation images")
    ap.add_argument("--unpaired", type=int, default=0, help="unpaired validation images")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--first", nargs="+", default=["R0_1", "D_1", "A_1"], help="always run, in this order")
    ap.add_argument("--then", nargs="*", default=["D5_1", "B_1", "X_1", "R0_2", "D_2", "C_1", "L_1", "A_2", "B_2"],
                    help="run while the budget allows")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = ap.parse_args()
    end = time.time() + 3600 * args.hours
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for d in ("runs", "logs"):
        Path(d).mkdir(exist_ok=True)

    def forward(*_):  # must not wait here: the main thread already does, and that lock is not re-entrant
        global stopping
        stopping = True
        if child is None or child.returncode is not None:
            raise SystemExit(143)
        child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, forward)

    over = args.overrides
    sets = ["--set", *over] if over else []
    images = ["--n", str(args.n), "--unpaired", str(args.unpaired), "--batch", str(args.eval_batch), *sets]

    ok = run("base", [PY, "train.py", "--variant", "base", "--out", "runs/base", "--resume",
                      f"train.steps={args.base_steps}", *over])
    ok = ok and run("select", [PY, "scripts/eval_attention.py", "--ckpt", "runs/base/last.pt", "--select", "3",
                               "--out", "runs/base/blocks.json", *sets])
    if not ok:
        raise SystemExit("base stage failed, nothing to branch from")
    run("base_images", [PY, "scripts/eval_images.py", "--run", "runs/base", "--n", "48", "--unpaired", "48",
                        "--batch", str(args.eval_batch), *sets])

    def branch(tag):
        v, s = tag.split("_")
        out = f"runs/{v}_s{s}"
        variant, extra = PRESETS.get(v, (v, []))
        done = run(f"{tag}_train", [PY, "train.py", "--variant", variant, "--init", "runs/base/last.pt", "--blocks",
                                    "runs/base/blocks.json", "--out", out, "--resume", f"train.seed={s}",
                                    f"train.steps={args.branch_steps}", "train.lr=1e-5", *over, *extra])
        if done:
            pck = [PY, "scripts/eval_attention.py", "--ckpt", f"{out}/last.pt", "--blocks", "runs/base/blocks.json"]
            run(f"{tag}_pck", [*pck, "--out", f"{out}/pck.json", *sets])
            if Path("annotations/points.json").exists():
                run(f"{tag}_pck_real", [*pck, "--real", "annotations/points.json", "--out", f"{out}/pck_real.json", *sets])
            run(f"{tag}_images", [PY, "scripts/eval_images.py", "--run", out, *images])
            subprocess.run([PY, "scripts/compare.py"])

    for tag in args.first:
        branch(tag)
    for tag in args.then:
        sec = load()["seconds"]
        cost = [sum(x for k, x in sec.items() if k.startswith(f"{t}_")) for t in args.first]
        need = 1.1 * max(cost, default=0)
        if f"{tag}_images" not in load().get("done", []) and time.time() + need > end:
            say(f"{tag}: skipped, needs {need / 3600:.1f} h but only {(end - time.time()) / 3600:.1f} h left")
            continue
        branch(tag)
    say("PIPELINE FINISHED")


if __name__ == "__main__":
    main()
