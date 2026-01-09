from __future__ import annotations

from pathlib import Path

from currency_guard.config import deep_merge, load_config


def test_deep_merge() -> None:
    a = {"x": {"y": 1}, "z": 1}
    b = {"x": {"y": 2, "k": 3}}
    out = deep_merge(a, b)
    assert out["x"]["y"] == 2
    assert out["x"]["k"] == 3
    assert out["z"] == 1


def test_load_config_with_defaults(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("a: 1\nb:\n  c: 2\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("defaults:\n  - base.yaml\nb:\n  c: 5\n", encoding="utf-8")
    cfg = load_config(child)
    assert cfg["a"] == 1
    assert cfg["b"]["c"] == 5

