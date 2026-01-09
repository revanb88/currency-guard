"""Report generation for evaluation metrics and calibration.

Produces comprehensive JSON reports with:
  - Model metadata
  - Denomination metrics
  - Authenticity metrics
  - Calibration diagnostics
  - Condition-wise breakdowns
  - Operating points and thresholds
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.ml.metrics import (
    AuthMetrics,
    ConditionBreakdown,
    DenomMetrics,
    compute_auth_metrics,
    compute_condition_breakdown,
    compute_denom_metrics,
    get_operating_points,
)
from currency_guard.ml.calibration import (
    CalibrationDiagnostics,
    auto_calibrate,
    evaluate_calibration,
    fit_calibrator,
)

log = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """Complete evaluation report.

    Attributes:
        metadata: Model and evaluation metadata.
        denomination: Denomination classification metrics.
        authenticity: Authenticity scoring metrics.
        calibration: Calibration diagnostics.
        condition_breakdown: Metrics by condition.
        operating_points: Operating points at various FPR levels.
        recommended_thresholds: Recommended thresholds for deployment.
    """

    metadata: dict[str, Any]
    denomination: DenomMetrics | None = None
    authenticity: AuthMetrics | None = None
    calibration: CalibrationDiagnostics | None = None
    condition_breakdown: ConditionBreakdown | None = None
    operating_points: list[dict] | None = None
    recommended_thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self, include_curves: bool = False) -> dict:
        """Convert to JSON-serializable dictionary."""
        d = {
            "metadata": self.metadata,
            "denomination": self.denomination.to_dict() if self.denomination else None,
            "authenticity": self.authenticity.to_dict(include_curves=include_curves) if self.authenticity else None,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "condition_breakdown": self.condition_breakdown.to_dict() if self.condition_breakdown else None,
            "operating_points": self.operating_points,
            "recommended_thresholds": self.recommended_thresholds,
        }
        return d

    def to_json(self, path: Path, include_curves: bool = False, indent: int = 2) -> None:
        """Write report to JSON file.

        Args:
            path: Output file path.
            include_curves: Whether to include full ROC/PR curves.
            indent: JSON indentation level.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(include_curves=include_curves), f, indent=indent)
        log.info(f"Evaluation report saved to {path}")

    @classmethod
    def from_json(cls, path: Path) -> "EvaluationReport":
        """Load report from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(
            metadata=data.get("metadata", {}),
            recommended_thresholds=data.get("recommended_thresholds", {}),
        )


def generate_report(
    y_true_denom: np.ndarray | None = None,
    y_pred_denom: np.ndarray | None = None,
    y_proba_denom: np.ndarray | None = None,
    y_true_auth: np.ndarray | None = None,
    y_score_auth: np.ndarray | None = None,
    class_labels: list[int] | None = None,
    conditions: dict[str, np.ndarray] | None = None,
    calibration_method: str = "auto",
    model_name: str = "currency_guard",
    model_version: str = "1.0.0",
    dataset_name: str = "unknown",
    include_curves: bool = False,
) -> EvaluationReport:
    """Generate comprehensive evaluation report.

    Args:
        y_true_denom: True denomination labels.
        y_pred_denom: Predicted denomination labels.
        y_proba_denom: Predicted denomination probabilities (for top-k).
        y_true_auth: True authenticity labels (0=authentic, 1=counterfeit).
        y_score_auth: Predicted authenticity scores.
        class_labels: Denomination class labels.
        conditions: Condition arrays for breakdown (lighting, device, etc.).
        calibration_method: Calibration method ("temperature", "isotonic", "platt", "auto").
        model_name: Model identifier.
        model_version: Model version string.
        dataset_name: Dataset identifier.
        include_curves: Whether to include full ROC/PR curves.

    Returns:
        EvaluationReport with all computed metrics.
    """
    # Metadata
    metadata = {
        "model_name": model_name,
        "model_version": model_version,
        "dataset_name": dataset_name,
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "num_samples_denom": len(y_true_denom) if y_true_denom is not None else 0,
        "num_samples_auth": len(y_true_auth) if y_true_auth is not None else 0,
    }

    # Denomination metrics
    denom_metrics = None
    if y_true_denom is not None and y_pred_denom is not None:
        denom_metrics = compute_denom_metrics(
            y_true_denom,
            y_pred_denom,
            y_proba=y_proba_denom,
            class_labels=class_labels,
        )
        log.info(f"Denomination accuracy: {denom_metrics.accuracy:.4f}")

    # Authenticity metrics
    auth_metrics = None
    calibration_diag = None
    operating_points = None
    recommended_thresholds: dict[str, float] = {}

    if y_true_auth is not None and y_score_auth is not None:
        # Raw metrics
        auth_metrics = compute_auth_metrics(
            y_true_auth,
            y_score_auth,
            include_curves=include_curves,
        )
        log.info(f"Authenticity AUROC: {auth_metrics.auroc:.4f}, ECE: {auth_metrics.ece:.4f}")

        # Calibration
        if calibration_method == "auto":
            calibrator, calibration_diag = auto_calibrate(y_true_auth, y_score_auth)
        else:
            calibrator = fit_calibrator(y_true_auth, y_score_auth, method=calibration_method)
            calibration_diag = evaluate_calibration(y_true_auth, y_score_auth, calibrator)

        # Calibrated scores for operating points
        y_score_cal = calibrator.calibrate(y_score_auth)
        auth_metrics = compute_auth_metrics(
            y_true_auth,
            y_score_cal,
            include_curves=include_curves,
        )
        log.info(f"After calibration - ECE: {auth_metrics.ece:.4f}")

        # Operating points
        operating_points = get_operating_points(y_true_auth, y_score_cal)

        # Recommended thresholds
        recommended_thresholds = {
            "optimal_youden": float(auth_metrics.optimal_threshold),
            "high_recall_95": float(_threshold_for_recall(y_true_auth, y_score_cal, 0.95)),
            "high_precision_95": float(_threshold_for_precision(y_true_auth, y_score_cal, 0.95)),
            "low_fpr_01": float(_threshold_for_fpr(y_true_auth, y_score_cal, 0.01)),
        }

    # Condition breakdown
    condition_breakdown = None
    if conditions and y_true_auth is not None and y_score_auth is not None:
        condition_breakdown = compute_condition_breakdown(
            y_true_auth, y_score_auth, conditions
        )

    return EvaluationReport(
        metadata=metadata,
        denomination=denom_metrics,
        authenticity=auth_metrics,
        calibration=calibration_diag,
        condition_breakdown=condition_breakdown,
        operating_points=operating_points,
        recommended_thresholds=recommended_thresholds,
    )


def _threshold_for_recall(y_true: np.ndarray, y_score: np.ndarray, target: float) -> float:
    """Find threshold to achieve target recall."""
    thresholds = np.sort(np.unique(y_score))
    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(np.int64)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        if recall >= target:
            return float(thresh)
    return 0.0


def _threshold_for_precision(y_true: np.ndarray, y_score: np.ndarray, target: float) -> float:
    """Find threshold to achieve target precision."""
    thresholds = np.sort(np.unique(y_score))[::-1]
    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(np.int64)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        if precision >= target:
            return float(thresh)
    return 1.0


def _threshold_for_fpr(y_true: np.ndarray, y_score: np.ndarray, target: float) -> float:
    """Find threshold to achieve target FPR."""
    thresholds = np.sort(np.unique(y_score))[::-1]
    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(np.int64)
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        if fpr <= target:
            return float(thresh)
    return 1.0


def print_report_summary(report: EvaluationReport) -> None:
    """Print a human-readable summary of the report."""
    print("\n" + "=" * 60)
    print("EVALUATION REPORT SUMMARY")
    print("=" * 60)

    print(f"\nModel: {report.metadata.get('model_name', 'N/A')} v{report.metadata.get('model_version', 'N/A')}")
    print(f"Dataset: {report.metadata.get('dataset_name', 'N/A')}")
    print(f"Timestamp: {report.metadata.get('evaluation_timestamp', 'N/A')}")

    if report.denomination:
        print("\n--- Denomination Metrics ---")
        print(f"  Accuracy: {report.denomination.accuracy:.4f}")
        if report.denomination.top_k_accuracy:
            for k, acc in report.denomination.top_k_accuracy.items():
                print(f"  Top-{k} Accuracy: {acc:.4f}")
        print(f"  Samples: {report.denomination.num_samples}")

    if report.authenticity:
        print("\n--- Authenticity Metrics ---")
        print(f"  AUROC: {report.authenticity.auroc:.4f}")
        print(f"  PR-AUC: {report.authenticity.pr_auc:.4f}")
        print(f"  ECE (calibration): {report.authenticity.ece:.4f}")
        print(f"  Brier Score: {report.authenticity.brier_score:.6f}")
        print(f"  Optimal Threshold: {report.authenticity.optimal_threshold:.4f}")
        print(f"  F1 @ Optimal: {report.authenticity.f1_at_threshold:.4f}")

        print("\n  FPR @ TPR:")
        for tpr, fpr in report.authenticity.fpr_at_tpr.items():
            print(f"    TPR={tpr}: FPR={fpr:.4f}")

    if report.calibration:
        print("\n--- Calibration ---")
        print(f"  ECE Before: {report.calibration.ece_before:.4f}")
        print(f"  ECE After: {report.calibration.ece_after:.4f}")
        print(f"  Brier Before: {report.calibration.brier_before:.6f}")
        print(f"  Brier After: {report.calibration.brier_after:.6f}")
        if report.calibration.temperature:
            print(f"  Temperature: {report.calibration.temperature:.4f}")

    if report.recommended_thresholds:
        print("\n--- Recommended Thresholds ---")
        for name, thresh in report.recommended_thresholds.items():
            print(f"  {name}: {thresh:.4f}")

    if report.condition_breakdown:
        cb = report.condition_breakdown
        if cb.by_lighting:
            print("\n--- By Lighting Condition ---")
            for cond, metrics in cb.by_lighting.items():
                auroc = metrics.get("auroc", "N/A")
                n = metrics.get("n", 0)
                print(f"  {cond}: AUROC={auroc}, n={n}")

        if cb.by_device:
            print("\n--- By Device ---")
            for cond, metrics in cb.by_device.items():
                auroc = metrics.get("auroc", "N/A")
                n = metrics.get("n", 0)
                print(f"  {cond}: AUROC={auroc}, n={n}")

    print("\n" + "=" * 60)
