from __future__ import annotations

from pathlib import Path

from currency_guard.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.ml.train import train_models


def test_joblib_inference_end_to_end(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "synth"
    artifacts_dir = tmp_path / "artifacts"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    spec = SyntheticSpec(
        seed=2,
        denominations=[10, 20],
        images_per_denom=10,
        image_size=(128, 64),
        counterfeit_rate=0.3,
    )
    generate_synthetic_dataset(dataset_dir, spec)

    cfg = {"train": {"test_size": 0.2, "random_state": 2, "epochs": 20, "lr": 0.3}}
    train_models(dataset_dir=dataset_dir, artifacts_dir=artifacts_dir, cfg=cfg)

    demo_cfg = {
        "inference": {
            "use_onnx_if_available": False,
            "denom_model": {"onnx_path": "missing.onnx", "joblib_path": str(artifacts_dir / "denom_pipeline.pkl")},
            "counterfeit_model": {
                "onnx_path": "missing.onnx",
                "joblib_path": str(artifacts_dir / "counterfeit_pipeline.pkl"),
            },
        }
    }
    rec = CurrencyRecognizer.from_config(demo_cfg, repo_root=Path("/"))
    sample = next((dataset_dir / "images").rglob("*.png"))
    pred = rec.predict_image_path(sample)

    assert pred.denomination in {10, 20}
    assert 0.0 <= pred.counterfeit_risk <= 1.0
    assert 0.0 <= pred.denomination_confidence <= 1.0

