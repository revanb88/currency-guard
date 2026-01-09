from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file with a simple `defaults` include mechanism.

    Supported structure:
      - Top-level key `defaults: [base.yaml]` loads sibling files relative to the current file.
      - Later keys override earlier keys (shallow-then-deep merge).
    """
    path = Path(path)
    raw = _read_yaml(path)

    defaults = raw.pop("defaults", None)
    if defaults:
        merged: dict[str, Any] = {}
        for rel in defaults:
            merged = deep_merge(merged, _read_yaml(path.parent / rel))
        merged = deep_merge(merged, raw)
        return merged

    return raw


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config: {path}")
    return data


def deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `b` into `a` and return a new dict."""
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class Paths:
    data_dir: Path
    synth_dir: Path
    artifacts_dir: Path


def parse_paths(cfg: dict[str, Any], repo_root: Path) -> Paths:
    paths = cfg.get("paths", {})
    return Paths(
        data_dir=(repo_root / Path(paths.get("data_dir", "data"))).resolve(),
        synth_dir=(repo_root / Path(paths.get("synth_dir", "data/synth"))).resolve(),
        artifacts_dir=(repo_root / Path(paths.get("artifacts_dir", "artifacts"))).resolve(),
    )

