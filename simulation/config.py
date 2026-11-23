"""Load the project configuration (configs/default.json, optionally merged with an override file)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from simulation.sumo_utils import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.json"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(override_path: str | Path | None = None) -> dict:
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    if override_path:
        with open(override_path, encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
