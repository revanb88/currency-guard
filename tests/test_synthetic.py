from __future__ import annotations

from pathlib import Path

from currency_guard.data.synthetic import SyntheticSpec, generate_synthetic_dataset


def test_generate_synthetic_dataset(tmp_path: Path) -> None:
    spec = SyntheticSpec(
        seed=1,
        denominations=[10, 20],
        images_per_denom=3,
        image_size=(64, 32),
        counterfeit_rate=0.3,
    )
    labels_path = generate_synthetic_dataset(tmp_path, spec)
    assert labels_path.exists()
    assert (tmp_path / "images").exists()

