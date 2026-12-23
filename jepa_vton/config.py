import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """dict with attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(x):
    return Config({k: _wrap(v) for k, v in x.items()}) if isinstance(x, dict) else x


def apply_overrides(cfg, overrides):
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"Unknown config key: {key}")
        old, new = node[leaf], yaml.safe_load(value)
        if isinstance(old, float) and not isinstance(new, bool):
            new = float(new)
        node[leaf] = new
    return cfg


def load_config(path, overrides=()):
    cfg = _wrap(yaml.safe_load(Path(path).read_text()))
    return apply_overrides(cfg, overrides)


def load_env():
    """Read HF_TOKEN from .env without printing it."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
