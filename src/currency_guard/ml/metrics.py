"""Evaluation metrics for currency recognition and authenticity scoring.

This module provides:
  - Denomination metrics: accuracy, top-k, confusion matrix
  - Authenticity metrics: AUROC, PR-AUC, FPR@TPR, calibration (ECE)
  - Condition-wise breakdown by lighting/blur/device
  - Threshold selection utilities
  - Report generation

All metrics work with numpy arrays, no sklearn dependency.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Denomination Metrics
# ---------------------------------------------------------------------------


@dataclass
class DenomMetrics:
    """Metrics for denomination classification.

    Attributes:
        accuracy: Overall classification accuracy.
        top_k_accuracy: Top-k accuracy (k=3 by default).
        per_class_accuracy: Accuracy per denomination class.
        confusion_matrix: Confusion matrix as 2D array.
        class_labels: Labels for confusion matrix rows/columns.
        num_samples: Total number of samples.
    """

    accuracy: float
    top_k_accuracy: dict[int, float]  # k -> accuracy
    per_class_accuracy: dict[int, float]  # class_label -> accuracy
    confusion_matrix: np.ndarray
    class_labels: list[int]
    num_samples: int

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "accuracy": round(self.accuracy, 4),
            "top_k_accuracy": {str(k): round(v, 4) for k, v in self.top_k_accuracy.items()},
            "per_class_accuracy": {str(k): round(v, 4) for k, v in self.per_class_accuracy.items()},
            "confusion_matrix": self.confusion_matrix.tolist(),
            "class_labels": self.class_labels,
            "num_samples": self.num_samples,
        }


def compute_denom_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_labels: list[int] | None = None,
    top_k: list[int] | None = None,
) -> DenomMetrics:
    """Compute denomination classification metrics.

    Args:
        y_true: True class indices, shape (N,).
        y_pred: Predicted class indices, shape (N,).
        y_proba: Predicted probabilities, shape (N, K) for top-k metrics.
        class_labels: Optional class labels for confusion matrix.
        top_k: List of k values for top-k accuracy (default [1, 3, 5]).

    Returns:
        DenomMetrics with all computed metrics.
    """
    top_k = top_k or [1, 3, 5]
    n = len(y_true)

    # Accuracy
    accuracy = float((y_pred == y_true).mean())

    # Top-k accuracy
    top_k_acc: dict[int, float] = {1: accuracy}
    if y_proba is not None:
        for k in top_k:
            if k == 1:
                continue
            top_k_pred = np.argsort(y_proba, axis=1)[:, -k:]  # Top k indices
            hits = np.array([y_true[i] in top_k_pred[i] for i in range(n)])
            top_k_acc[k] = float(hits.mean())

    # Per-class accuracy
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    if class_labels is None:
        class_labels = sorted(unique_classes.tolist())

    per_class_acc: dict[int, float] = {}
    for cls in class_labels:
        mask = y_true == cls
        if mask.sum() > 0:
            per_class_acc[cls] = float((y_pred[mask] == cls).mean())
        else:
            per_class_acc[cls] = 0.0

    # Confusion matrix
    n_classes = len(class_labels)
    label_to_idx = {label: i for i, label in enumerate(class_labels)}
    conf_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        true_idx = label_to_idx.get(int(true_label), 0)
        pred_idx = label_to_idx.get(int(pred_label), 0)
        conf_matrix[true_idx, pred_idx] += 1

    return DenomMetrics(
        accuracy=accuracy,
        top_k_accuracy=top_k_acc,
        per_class_accuracy=per_class_acc,
        confusion_matrix=conf_matrix,
        class_labels=class_labels,
        num_samples=n,
    )


# ---------------------------------------------------------------------------
# Authenticity Metrics
# ---------------------------------------------------------------------------


@dataclass
class AuthMetrics:
    """Metrics for authenticity scoring.

    Attributes:
        auroc: Area Under ROC Curve.
        pr_auc: Area Under Precision-Recall Curve.
        fpr_at_tpr: FPR at various TPR thresholds.
        tpr_at_fpr: TPR at various FPR thresholds.
        ece: Expected Calibration Error.
        brier_score: Brier score (MSE of probabilities).
        optimal_threshold: Optimal threshold (Youden's J).
        accuracy_at_threshold: Accuracy at optimal threshold.
        precision_at_threshold: Precision at optimal threshold.
        recall_at_threshold: Recall at optimal threshold.
        f1_at_threshold: F1 score at optimal threshold.
        num_positive: Number of positive samples (counterfeit).
        num_negative: Number of negative samples (authentic).
    """

    auroc: float
    pr_auc: float
    fpr_at_tpr: dict[float, float]  # TPR threshold -> FPR
    tpr_at_fpr: dict[float, float]  # FPR threshold -> TPR
    ece: float
    brier_score: float
    optimal_threshold: float
    accuracy_at_threshold: float
    precision_at_threshold: float
    recall_at_threshold: float
    f1_at_threshold: float
    num_positive: int
    num_negative: int
    roc_curve: dict | None = None  # Optional: full ROC curve points
    pr_curve: dict | None = None  # Optional: full PR curve points

    def to_dict(self, include_curves: bool = False) -> dict:
        """Convert to JSON-serializable dictionary."""
        d = {
            "auroc": round(self.auroc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "fpr_at_tpr": {str(k): round(v, 4) for k, v in self.fpr_at_tpr.items()},
            "tpr_at_fpr": {str(k): round(v, 4) for k, v in self.tpr_at_fpr.items()},
            "ece": round(self.ece, 4),
            "brier_score": round(self.brier_score, 6),
            "optimal_threshold": round(self.optimal_threshold, 4),
            "accuracy_at_threshold": round(self.accuracy_at_threshold, 4),
            "precision_at_threshold": round(self.precision_at_threshold, 4),
            "recall_at_threshold": round(self.recall_at_threshold, 4),
            "f1_at_threshold": round(self.f1_at_threshold, 4),
            "num_positive": self.num_positive,
            "num_negative": self.num_negative,
        }
        if include_curves and self.roc_curve:
            d["roc_curve"] = self.roc_curve
        if include_curves and self.pr_curve:
            d["pr_curve"] = self.pr_curve
        return d


def compute_auth_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    tpr_thresholds: list[float] | None = None,
    fpr_thresholds: list[float] | None = None,
    n_bins: int = 10,
    include_curves: bool = False,
) -> AuthMetrics:
    """Compute authenticity scoring metrics.

    Args:
        y_true: True binary labels (0=authentic, 1=counterfeit), shape (N,).
        y_score: Predicted risk scores in [0, 1], shape (N,).
        tpr_thresholds: TPR values for computing FPR@TPR.
        fpr_thresholds: FPR values for computing TPR@FPR.
        n_bins: Number of bins for calibration error.
        include_curves: Whether to include full ROC/PR curves.

    Returns:
        AuthMetrics with all computed metrics.
    """
    tpr_thresholds = tpr_thresholds or [0.90, 0.95, 0.99]
    fpr_thresholds = fpr_thresholds or [0.01, 0.05, 0.10]

    y_true = y_true.astype(np.int64)
    y_score = y_score.astype(np.float64)

    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    # ROC AUC
    auroc, roc_curve = compute_roc_auc(y_true, y_score, return_curve=True)

    # PR AUC
    pr_auc, pr_curve = compute_pr_auc(y_true, y_score, return_curve=True)

    # FPR at fixed TPR
    fpr_at_tpr = compute_fpr_at_tpr(y_true, y_score, tpr_thresholds)

    # TPR at fixed FPR
    tpr_at_fpr = compute_tpr_at_fpr(y_true, y_score, fpr_thresholds)

    # Calibration error (ECE)
    ece = compute_ece(y_true, y_score, n_bins=n_bins)

    # Brier score
    brier = float(np.mean((y_score - y_true) ** 2))

    # Optimal threshold and metrics
    opt_threshold = compute_optimal_threshold(y_true, y_score)
    y_pred = (y_score >= opt_threshold).astype(np.int64)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return AuthMetrics(
        auroc=auroc,
        pr_auc=pr_auc,
        fpr_at_tpr=fpr_at_tpr,
        tpr_at_fpr=tpr_at_fpr,
        ece=ece,
        brier_score=brier,
        optimal_threshold=opt_threshold,
        accuracy_at_threshold=accuracy,
        precision_at_threshold=precision,
        recall_at_threshold=recall,
        f1_at_threshold=f1,
        num_positive=n_pos,
        num_negative=n_neg,
        roc_curve=roc_curve if include_curves else None,
        pr_curve=pr_curve if include_curves else None,
    )


def compute_roc_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    return_curve: bool = False,
) -> tuple[float, dict | None] | float:
    """Compute ROC AUC using rank statistics.

    Args:
        y_true: True binary labels, shape (N,).
        y_score: Predicted scores, shape (N,).
        return_curve: Whether to return full ROC curve.

    Returns:
        AUC value, and optionally ROC curve dict with 'fpr', 'tpr', 'thresholds'.
    """
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return (float("nan"), None) if return_curve else float("nan")

    # Sort by score descending
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    # Compute ROC curve
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)
    tpr = tps / n_pos
    fpr = fps / n_neg

    # Prepend (0, 0)
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])
    thresholds = np.concatenate([[y_score_sorted[0] + 1], y_score_sorted])

    # AUC using trapezoidal rule
    auc = float(np.trapezoid(tpr, fpr))

    if return_curve:
        # Subsample for storage
        n_points = min(100, len(fpr))
        indices = np.linspace(0, len(fpr) - 1, n_points).astype(int)
        curve = {
            "fpr": fpr[indices].tolist(),
            "tpr": tpr[indices].tolist(),
            "thresholds": thresholds[indices].tolist(),
        }
        return auc, curve

    return auc


def compute_pr_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    return_curve: bool = False,
) -> tuple[float, dict | None] | float:
    """Compute Precision-Recall AUC.

    Args:
        y_true: True binary labels, shape (N,).
        y_score: Predicted scores, shape (N,).
        return_curve: Whether to return full PR curve.

    Returns:
        PR-AUC value, and optionally PR curve dict with 'precision', 'recall'.
    """
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())

    if n_pos == 0:
        return (float("nan"), None) if return_curve else float("nan")

    # Sort by score descending
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]

    # Compute precision and recall at each threshold
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    precision = tps / (tps + fps)
    recall = tps / n_pos

    # Prepend (recall=0, precision=1)
    precision = np.concatenate([[1], precision])
    recall = np.concatenate([[0], recall])

    # AUC using trapezoidal rule (integrate precision w.r.t recall)
    # Sort by recall for proper integration
    sort_idx = np.argsort(recall)
    recall_sorted = recall[sort_idx]
    precision_sorted = precision[sort_idx]

    auc = float(np.trapezoid(precision_sorted, recall_sorted))

    if return_curve:
        n_points = min(100, len(precision))
        indices = np.linspace(0, len(precision) - 1, n_points).astype(int)
        curve = {
            "precision": precision[indices].tolist(),
            "recall": recall[indices].tolist(),
        }
        return auc, curve

    return auc


def compute_fpr_at_tpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    tpr_targets: list[float],
) -> dict[float, float]:
    """Compute FPR at fixed TPR thresholds.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        tpr_targets: Target TPR values (e.g., [0.90, 0.95, 0.99]).

    Returns:
        Dictionary mapping TPR target to achieved FPR.
    """
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return {t: float("nan") for t in tpr_targets}

    # Sort by score descending
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)
    tpr = tps / n_pos
    fpr = fps / n_neg

    result: dict[float, float] = {}
    for target in tpr_targets:
        # Find first index where TPR >= target
        idx = np.searchsorted(tpr, target)
        if idx < len(fpr):
            result[target] = float(fpr[idx])
        else:
            result[target] = float(fpr[-1])

    return result


def compute_tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fpr_targets: list[float],
) -> dict[float, float]:
    """Compute TPR at fixed FPR thresholds.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        fpr_targets: Target FPR values (e.g., [0.01, 0.05, 0.10]).

    Returns:
        Dictionary mapping FPR target to achieved TPR.
    """
    y_true = y_true.astype(np.int64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return {t: float("nan") for t in fpr_targets}

    # Sort by score descending
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)
    tpr = tps / n_pos
    fpr = fps / n_neg

    result: dict[float, float] = {}
    for target in fpr_targets:
        # Find last index where FPR <= target
        valid_mask = fpr <= target
        if valid_mask.any():
            idx = np.where(valid_mask)[0][-1]
            result[target] = float(tpr[idx])
        else:
            result[target] = 0.0

    return result


def compute_ece(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE measures how well predicted probabilities match actual frequencies.
    Lower is better; 0 means perfectly calibrated.

    Args:
        y_true: True binary labels.
        y_score: Predicted probabilities.
        n_bins: Number of bins for grouping predictions.

    Returns:
        ECE value in [0, 1].
    """
    y_true = y_true.astype(np.float64)
    y_score = y_score.astype(np.float64)
    n = len(y_true)

    if n == 0:
        return 0.0

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (y_score >= bin_edges[i]) & (y_score < bin_edges[i + 1])
        if i == n_bins - 1:  # Include 1.0 in last bin
            mask = (y_score >= bin_edges[i]) & (y_score <= bin_edges[i + 1])

        n_bin = mask.sum()
        if n_bin > 0:
            avg_confidence = y_score[mask].mean()
            avg_accuracy = y_true[mask].mean()
            ece += (n_bin / n) * abs(avg_confidence - avg_accuracy)

    return float(ece)


def compute_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "youden",
) -> float:
    """Compute optimal classification threshold.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        method: Method for threshold selection:
            - "youden": Maximizes TPR - FPR (Youden's J statistic)
            - "f1": Maximizes F1 score
            - "balanced": Balances precision and recall

    Returns:
        Optimal threshold value.
    """
    y_true = y_true.astype(np.int64)
    thresholds = np.unique(y_score)

    if len(thresholds) == 0:
        return 0.5

    best_threshold = 0.5
    best_score = -float("inf")

    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(np.int64)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()

        if method == "youden":
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            score = tpr - fpr
        elif method == "f1":
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        elif method == "balanced":
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            score = min(precision, recall)
        else:
            score = tp + tn  # Default: accuracy

        if score > best_score:
            best_score = score
            best_threshold = thresh

    return float(best_threshold)


# ---------------------------------------------------------------------------
# Condition-wise Breakdown
# ---------------------------------------------------------------------------


@dataclass
class ConditionBreakdown:
    """Metrics broken down by condition (lighting, device, etc.).

    Attributes:
        by_lighting: Metrics per lighting condition.
        by_device: Metrics per device.
        by_quality: Metrics per quality level.
    """

    by_lighting: dict[str, dict]
    by_device: dict[str, dict]
    by_quality: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "by_lighting": self.by_lighting,
            "by_device": self.by_device,
            "by_quality": self.by_quality,
        }


def compute_condition_breakdown(
    y_true: np.ndarray,
    y_score: np.ndarray,
    conditions: dict[str, np.ndarray],
    metric_fn: str = "auroc",
) -> ConditionBreakdown:
    """Compute metrics broken down by conditions.

    Args:
        y_true: True labels.
        y_score: Predicted scores.
        conditions: Dict mapping condition name to array of condition values.
            Example: {"lighting": ["daylight", "indoor", ...], "device": ["iphone14", ...]}
        metric_fn: Metric to compute ("auroc", "accuracy", "ece").

    Returns:
        ConditionBreakdown with per-condition metrics.
    """
    by_lighting: dict[str, dict] = {}
    by_device: dict[str, dict] = {}
    by_quality: dict[str, dict] = {}

    # Group by lighting
    if "lighting" in conditions:
        lighting = conditions["lighting"]
        for cond in np.unique(lighting):
            mask = lighting == cond
            if mask.sum() > 10:  # Minimum samples
                metrics = _compute_subset_metrics(
                    y_true[mask], y_score[mask], metric_fn
                )
                by_lighting[str(cond)] = metrics

    # Group by device
    if "device" in conditions:
        devices = conditions["device"]
        for cond in np.unique(devices):
            mask = devices == cond
            if mask.sum() > 10:
                metrics = _compute_subset_metrics(
                    y_true[mask], y_score[mask], metric_fn
                )
                by_device[str(cond)] = metrics

    # Group by quality
    if "quality" in conditions:
        quality = conditions["quality"]
        for cond in np.unique(quality):
            mask = quality == cond
            if mask.sum() > 5:
                metrics = _compute_subset_metrics(
                    y_true[mask], y_score[mask], metric_fn
                )
                by_quality[str(cond)] = metrics

    return ConditionBreakdown(
        by_lighting=by_lighting,
        by_device=by_device,
        by_quality=by_quality,
    )


def _compute_subset_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: str,
) -> dict:
    """Compute metrics for a subset."""
    n = len(y_true)
    n_pos = int(y_true.sum())

    if metric_fn == "auroc":
        auroc = compute_roc_auc(y_true, y_score)
        return {"auroc": round(auroc, 4) if not np.isnan(auroc) else None, "n": n, "n_pos": n_pos}
    elif metric_fn == "accuracy":
        y_pred = (y_score >= 0.5).astype(np.int64)
        acc = float((y_pred == y_true).mean())
        return {"accuracy": round(acc, 4), "n": n, "n_pos": n_pos}
    elif metric_fn == "ece":
        ece = compute_ece(y_true, y_score)
        return {"ece": round(ece, 4), "n": n, "n_pos": n_pos}
    else:
        return {"n": n, "n_pos": n_pos}


# ---------------------------------------------------------------------------
# Threshold Selection Utilities
# ---------------------------------------------------------------------------


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_metric: str = "fpr",
    target_value: float = 0.05,
) -> tuple[float, dict]:
    """Select threshold to achieve a target metric.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        target_metric: Metric to target ("fpr", "tpr", "precision", "recall").
        target_value: Target value for the metric.

    Returns:
        Tuple of (threshold, achieved_metrics).
    """
    y_true = y_true.astype(np.int64)
    thresholds = np.sort(np.unique(y_score))[::-1]

    best_threshold = 0.5
    best_diff = float("inf")
    best_metrics: dict = {}

    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(np.int64)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tpr

        if target_metric == "fpr":
            current = fpr
        elif target_metric == "tpr":
            current = tpr
        elif target_metric == "precision":
            current = precision
        elif target_metric == "recall":
            current = recall
        else:
            current = fpr

        diff = abs(current - target_value)
        if diff < best_diff:
            best_diff = diff
            best_threshold = thresh
            best_metrics = {
                "threshold": round(float(thresh), 4),
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "accuracy": round((tp + tn) / len(y_true), 4),
            }

    return float(best_threshold), best_metrics


def get_operating_points(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fpr_targets: list[float] | None = None,
) -> list[dict]:
    """Get operating points at different FPR levels.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        fpr_targets: Target FPR levels (default: [0.001, 0.01, 0.05, 0.10, 0.20]).

    Returns:
        List of operating point dictionaries.
    """
    fpr_targets = fpr_targets or [0.001, 0.01, 0.05, 0.10, 0.20]

    operating_points = []
    for target_fpr in fpr_targets:
        thresh, metrics = select_threshold(
            y_true, y_score, target_metric="fpr", target_value=target_fpr
        )
        metrics["target_fpr"] = target_fpr
        operating_points.append(metrics)

    return operating_points
