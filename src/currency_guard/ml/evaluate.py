from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.data.dataset import load_rgb, read_labels_csv
from currency_guard.ml.features import featurize_rgb01

log = logging.getLogger(__name__)


def evaluate_models(dataset_dir: Path, artifacts_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    items = read_labels_csv(dataset_dir)
    X = np.stack([featurize_rgb01(load_rgb(it.path)) for it in items], axis=0)
    y_denom = np.array([it.denomination for it in items], dtype=np.int64)
    y_cf = np.array([it.counterfeit for it in items], dtype=np.int64)

    denom = pickle.loads((artifacts_dir / "denom_pipeline.pkl").read_bytes())
    cf = pickle.loads((artifacts_dir / "counterfeit_pipeline.pkl").read_bytes())

    split = np.load(artifacts_dir / "split_indices.npz")
    idx_test = split["idx_test"]

    denom_pred = denom.predict(X[idx_test])
    denom_acc = float((denom_pred == y_denom[idx_test]).mean())

    # counterfeit risk score = P(counterfeit=1)
    cf_proba = cf.predict_proba(X[idx_test])[:, 1]
    cf_auc = float(_roc_auc(y_cf[idx_test], cf_proba))
    cf_brier = float(np.mean((cf_proba - y_cf[idx_test].astype(np.float32)) ** 2))

    metrics = {
        "denom_accuracy": denom_acc,
        "counterfeit_auc": cf_auc,
        "counterfeit_brier": cf_brier,
        "num_test": int(len(idx_test)),
    }
    log.info("Eval metrics: %s", metrics)
    return metrics


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC with rank statistics (no sklearn dependency)."""
    y_true = y_true.astype(np.int64)
    order = np.argsort(y_score)
    y_true = y_true[order]
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y_true) + 1, dtype=np.float64)
    sum_ranks_pos = float(ranks[y_true == 1].sum())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)

