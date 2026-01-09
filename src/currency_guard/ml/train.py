from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.data.dataset import load_rgb, read_labels_csv
from currency_guard.ml.features import featurize_rgb01
from currency_guard.ml.simple_models import (
    LogisticBinaryClassifier,
    Pipeline,
    SoftmaxClassifier,
    StandardScaler,
)

log = logging.getLogger(__name__)


def train_models(dataset_dir: Path, artifacts_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Train baseline models and write artifacts.

    Outputs:
      - denom_pipeline.joblib
      - counterfeit_pipeline.joblib
      - split indices (for reproducible eval)
    """
    items = read_labels_csv(dataset_dir)
    if not items:
        raise ValueError(f"No labeled examples found in {dataset_dir}")

    X = np.stack([featurize_rgb01(load_rgb(it.path)) for it in items], axis=0)
    y_denom = np.array([it.denomination for it in items], dtype=np.int64)
    y_cf = np.array([it.counterfeit for it in items], dtype=np.int64)

    train_cfg = cfg.get("train", {})
    test_size = float(train_cfg.get("test_size", 0.2))
    random_state = int(train_cfg.get("random_state", 7))
    epochs = int(train_cfg.get("epochs", 60))
    lr = float(train_cfg.get("lr", 0.2))

    idx = np.arange(len(items))
    rng = np.random.default_rng(random_state)

    # stratified split by denomination (simple per-class sampling)
    idx_train: list[int] = []
    idx_test: list[int] = []
    for denom in np.unique(y_denom):
        cls_idx = idx[y_denom == denom]
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_size)))
        idx_test.extend(cls_idx[:n_test].tolist())
        idx_train.extend(cls_idx[n_test:].tolist())
    idx_train = np.array(idx_train, dtype=np.int64)
    idx_test = np.array(idx_test, dtype=np.int64)

    denom_pipe = Pipeline(StandardScaler(), SoftmaxClassifier())
    cf_pipe = Pipeline(StandardScaler(), LogisticBinaryClassifier())

    denom_pipe.fit(X[idx_train], y_denom[idx_train], lr=lr, epochs=epochs)
    cf_pipe.fit(X[idx_train], y_cf[idx_train], lr=lr, epochs=max(epochs, 80))

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    denom_path = artifacts_dir / "denom_pipeline.pkl"
    cf_path = artifacts_dir / "counterfeit_pipeline.pkl"
    denom_path.write_bytes(pickle.dumps(denom_pipe))
    cf_path.write_bytes(pickle.dumps(cf_pipe))

    split_path = artifacts_dir / "split_indices.npz"
    np.savez(split_path, idx_train=idx_train, idx_test=idx_test)

    log.info("Saved denom pipeline: %s", denom_path)
    log.info("Saved counterfeit pipeline: %s", cf_path)
    log.info("Saved split indices: %s", split_path)

    return {
        "denom_model_path": str(denom_path),
        "counterfeit_model_path": str(cf_path),
        "split_indices_path": str(split_path),
        "num_samples": len(items),
    }

