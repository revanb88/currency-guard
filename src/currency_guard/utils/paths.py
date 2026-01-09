from __future__ import annotations

from pathlib import Path


def repo_root_from_file(file: str | Path) -> Path:
    """Resolve repo root assuming `.../Project01/src/currency_guard/...`."""
    p = Path(file).resolve()
    for parent in [p, *p.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate repo root (missing pyproject.toml)")

