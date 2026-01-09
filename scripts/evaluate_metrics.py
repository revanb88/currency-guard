#!/usr/bin/env python
"""Comprehensive evaluation with metrics, calibration, and report generation.

Usage:
    python scripts/evaluate_metrics.py [--config configs/train.yaml]
    python scripts/evaluate_metrics.py --output-dir reports/

This script:
  1. Loads trained models and test data
  2. Computes denomination metrics (accuracy, top-k, confusion matrix)
  3. Computes authenticity metrics (AUROC, PR-AUC, FPR@TPR, ECE)
  4. Performs score calibration (temperature scaling / isotonic)
  5. Generates condition-wise breakdown (if conditions available)
  6. Produces a comprehensive JSON report
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np

# Add src to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from currency_guard.config import load_config
from currency_guard.data.dataset import load_rgb, read_labels_csv
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.features import featurize_rgb01
from currency_guard.ml.metrics import (
    compute_auth_metrics,
    compute_condition_breakdown,
    compute_denom_metrics,
    get_operating_points,
)
from currency_guard.ml.calibration import auto_calibrate, fit_calibrator, evaluate_calibration
from currency_guard.ml.report import EvaluationReport, generate_report, print_report_summary

log = logging.getLogger(__name__)


def load_test_data(
    dataset_dir: Path, artifacts_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load test data and labels.

    Returns:
        Tuple of (X_test, y_denom_test, y_auth_test, test_indices).
    """
    items = read_labels_csv(dataset_dir)

    # Load features
    log.info(f"Loading {len(items)} images from {dataset_dir}")
    X = np.stack([featurize_rgb01(load_rgb(it.path)) for it in items], axis=0)

    # Load labels
    y_denom = np.array([it.denomination for it in items], dtype=np.int64)
    y_auth = np.array([it.counterfeit for it in items], dtype=np.int64)

    # Load test indices
    split_path = artifacts_dir / "split_indices.npz"
    if split_path.exists():
        split = np.load(split_path)
        idx_test = split["idx_test"]
        log.info(f"Loaded {len(idx_test)} test indices from {split_path}")
    else:
        # Use all data as test
        idx_test = np.arange(len(items))
        log.warning(f"No split found at {split_path}, using all {len(items)} samples")

    return X[idx_test], y_denom[idx_test], y_auth[idx_test], idx_test


def generate_synthetic_conditions(n_samples: int) -> dict[str, np.ndarray]:
    """Generate synthetic condition labels for demonstration.

    In production, these would come from metadata in the manifest.
    """
    rng = np.random.default_rng(42)

    lighting = rng.choice(
        ["daylight", "indoor_bright", "indoor_dim", "fluorescent"],
        size=n_samples,
    )

    device = rng.choice(
        ["iphone14", "pixel7", "samsung_s23", "budget_android"],
        size=n_samples,
    )

    quality = rng.choice(
        ["high", "medium", "low"],
        size=n_samples,
        p=[0.5, 0.35, 0.15],
    )

    return {
        "lighting": lighting,
        "device": device,
        "quality": quality,
    }


def main() -> int:
    """Run comprehensive evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate models with full metrics")
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs" / "train.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=repo_root / "artifacts",
        help="Directory with trained models",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=repo_root / "data" / "synth",
        help="Directory with test data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "reports",
        help="Directory for output reports",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        choices=["temperature", "isotonic", "platt", "auto"],
        default="auto",
        help="Calibration method",
    )
    parser.add_argument(
        "--include-curves",
        action="store_true",
        help="Include full ROC/PR curves in report",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging({"logging": {"level": log_level}})

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    cfg = load_config(args.config)
    log.info(f"Loaded config from {args.config}")

    # Load models
    denom_path = args.artifacts_dir / "denom_pipeline.pkl"
    auth_path = args.artifacts_dir / "counterfeit_pipeline.pkl"

    if not denom_path.exists() or not auth_path.exists():
        log.error(f"Models not found in {args.artifacts_dir}")
        log.error("Run: python scripts/train.py first")
        return 1

    denom_model = pickle.loads(denom_path.read_bytes())
    auth_model = pickle.loads(auth_path.read_bytes())
    log.info("Loaded denomination and authenticity models")

    # Load test data
    X_test, y_denom_true, y_auth_true, test_indices = load_test_data(
        args.dataset_dir, args.artifacts_dir
    )
    log.info(f"Test set: {len(X_test)} samples")

    # Get predictions
    y_denom_pred = denom_model.predict(X_test)
    y_denom_proba = denom_model.predict_proba(X_test)
    y_auth_score = auth_model.predict_proba(X_test)[:, 1]  # Counterfeit probability

    # Get unique classes
    class_labels = sorted(np.unique(np.concatenate([y_denom_true, y_denom_pred])).tolist())
    log.info(f"Classes: {class_labels}")

    # Generate synthetic conditions (in production, load from manifest)
    conditions = generate_synthetic_conditions(len(X_test))

    # Generate report
    log.info("Computing metrics...")
    report = generate_report(
        y_true_denom=y_denom_true,
        y_pred_denom=y_denom_pred,
        y_proba_denom=y_denom_proba,
        y_true_auth=y_auth_true,
        y_score_auth=y_auth_score,
        class_labels=class_labels,
        conditions=conditions,
        calibration_method=args.calibration,
        model_name="currency_guard",
        model_version="1.0.0",
        dataset_name="synth",
        include_curves=args.include_curves,
    )

    # Print summary
    print_report_summary(report)

    # Save JSON report
    report_path = args.output_dir / "evaluation_report.json"
    report.to_json(report_path, include_curves=args.include_curves)
    log.info(f"Full report saved to {report_path}")

    # Save separate metrics files
    if report.denomination:
        denom_path = args.output_dir / "denom_metrics.json"
        with open(denom_path, "w") as f:
            json.dump(report.denomination.to_dict(), f, indent=2)
        log.info(f"Denomination metrics saved to {denom_path}")

    if report.authenticity:
        auth_path = args.output_dir / "auth_metrics.json"
        with open(auth_path, "w") as f:
            json.dump(report.authenticity.to_dict(), f, indent=2)
        log.info(f"Authenticity metrics saved to {auth_path}")

    if report.calibration:
        cal_path = args.output_dir / "calibration.json"
        with open(cal_path, "w") as f:
            json.dump(report.calibration.to_dict(), f, indent=2)
        log.info(f"Calibration diagnostics saved to {cal_path}")

    if report.operating_points:
        op_path = args.output_dir / "operating_points.json"
        with open(op_path, "w") as f:
            json.dump(report.operating_points, f, indent=2)
        log.info(f"Operating points saved to {op_path}")

    # Final summary
    log.info("=" * 60)
    log.info("EVALUATION COMPLETE")
    if report.denomination:
        log.info(f"  Denomination Accuracy: {report.denomination.accuracy:.4f}")
    if report.authenticity:
        log.info(f"  Authenticity AUROC: {report.authenticity.auroc:.4f}")
        log.info(f"  Calibration ECE: {report.authenticity.ece:.4f}")
    log.info(f"  Reports saved to: {args.output_dir}")
    log.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
