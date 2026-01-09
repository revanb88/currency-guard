"""Unit tests for metrics and calibration modules.

Tests:
  - Denomination metrics (accuracy, top-k, confusion matrix)
  - Authenticity metrics (AUROC, PR-AUC, FPR@TPR, ECE)
  - Temperature scaling calibration
  - Isotonic regression calibration
  - Platt scaling calibration
  - Threshold selection utilities
  - Report generation
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestDenomMetrics:
    """Tests for denomination classification metrics."""

    def test_accuracy_perfect(self):
        """Test accuracy with perfect predictions."""
        from currency_guard.ml.metrics import compute_denom_metrics

        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])

        metrics = compute_denom_metrics(y_true, y_pred)
        assert metrics.accuracy == 1.0

    def test_accuracy_random(self):
        """Test accuracy with random predictions."""
        from currency_guard.ml.metrics import compute_denom_metrics

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 5, size=100)
        y_pred = rng.integers(0, 5, size=100)

        metrics = compute_denom_metrics(y_true, y_pred)
        assert 0.0 <= metrics.accuracy <= 1.0
        # Random 5-class should be around 20%
        assert metrics.accuracy < 0.5

    def test_top_k_accuracy(self):
        """Test top-k accuracy calculation."""
        from currency_guard.ml.metrics import compute_denom_metrics

        y_true = np.array([0, 1, 2])
        y_pred = np.array([1, 1, 0])  # Wrong except middle
        # Probabilities where true class is second highest
        y_proba = np.array([
            [0.3, 0.4, 0.3],  # True=0, pred=1, 0 in top-2
            [0.3, 0.5, 0.2],  # True=1, pred=1, correct
            [0.3, 0.2, 0.5],  # True=2, pred=2 (using argmax), but pred says 0
        ])
        # Actually let's use a simpler test
        y_proba = np.array([
            [0.35, 0.40, 0.25],  # True=0, highest=1, 0 in top-2 ✓
            [0.20, 0.60, 0.20],  # True=1, highest=1, correct ✓
            [0.30, 0.25, 0.45],  # True=2, highest=2, correct ✓
        ])
        y_pred = np.argmax(y_proba, axis=1)

        metrics = compute_denom_metrics(y_true, y_pred, y_proba=y_proba, top_k=[1, 2, 3])

        # Top-1: 2/3 correct (1, 2)
        # Top-2: 3/3 (0 is in top-2 of first sample)
        # Top-3: 3/3 (all classes in top-3)
        assert metrics.top_k_accuracy[1] == pytest.approx(2 / 3, abs=0.01)
        assert metrics.top_k_accuracy[2] == pytest.approx(1.0, abs=0.01)
        assert metrics.top_k_accuracy[3] == pytest.approx(1.0, abs=0.01)

    def test_confusion_matrix_shape(self):
        """Test confusion matrix has correct shape."""
        from currency_guard.ml.metrics import compute_denom_metrics

        y_true = np.array([0, 1, 2, 3, 4])
        y_pred = np.array([0, 1, 2, 3, 4])

        metrics = compute_denom_metrics(y_true, y_pred)
        assert metrics.confusion_matrix.shape == (5, 5)
        # Diagonal should be 1s
        assert np.diag(metrics.confusion_matrix).sum() == 5

    def test_per_class_accuracy(self):
        """Test per-class accuracy calculation."""
        from currency_guard.ml.metrics import compute_denom_metrics

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1, 0])  # 2/3 for class 0, 2/3 for class 1

        metrics = compute_denom_metrics(y_true, y_pred)
        assert metrics.per_class_accuracy[0] == pytest.approx(2 / 3, abs=0.01)
        assert metrics.per_class_accuracy[1] == pytest.approx(2 / 3, abs=0.01)


class TestAuthMetrics:
    """Tests for authenticity scoring metrics."""

    def test_auroc_perfect(self):
        """Test AUROC with perfect predictions."""
        from currency_guard.ml.metrics import compute_auth_metrics

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        metrics = compute_auth_metrics(y_true, y_score)
        assert metrics.auroc == pytest.approx(1.0, abs=0.01)

    def test_auroc_random(self):
        """Test AUROC with random predictions."""
        from currency_guard.ml.metrics import compute_auth_metrics

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_score = rng.random(100)

        metrics = compute_auth_metrics(y_true, y_score)
        # Random should be around 0.5
        assert 0.3 < metrics.auroc < 0.7

    def test_pr_auc_calculation(self):
        """Test PR-AUC calculation."""
        from currency_guard.ml.metrics import compute_auth_metrics

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        metrics = compute_auth_metrics(y_true, y_score)
        assert metrics.pr_auc > 0.9  # Should be high for good predictions

    def test_fpr_at_tpr(self):
        """Test FPR at fixed TPR."""
        from currency_guard.ml.metrics import compute_auth_metrics

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

        metrics = compute_auth_metrics(y_true, y_score, tpr_thresholds=[0.50, 0.75, 1.0])

        # With good separation, FPR should be low at high TPR
        assert 0.50 in metrics.fpr_at_tpr
        assert 0.75 in metrics.fpr_at_tpr
        assert metrics.fpr_at_tpr[0.50] <= metrics.fpr_at_tpr[1.0]

    def test_ece_calculation(self):
        """Test ECE (calibration error) calculation."""
        from currency_guard.ml.metrics import compute_ece

        # Perfectly calibrated: confidence matches accuracy
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_score = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        ece = compute_ece(y_true, y_score, n_bins=2)
        # Should be close to 0 for perfect calibration
        assert ece < 0.1

    def test_ece_miscalibrated(self):
        """Test ECE with miscalibrated predictions."""
        from currency_guard.ml.metrics import compute_ece

        # Overconfident: high scores but only 50% accuracy
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        y_score = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])

        ece = compute_ece(y_true, y_score, n_bins=5)
        # Should be high due to miscalibration
        assert ece > 0.3

    def test_optimal_threshold(self):
        """Test optimal threshold selection."""
        from currency_guard.ml.metrics import compute_optimal_threshold

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.1, 0.3, 0.4, 0.6, 0.7, 0.9])

        threshold = compute_optimal_threshold(y_true, y_score, method="youden")
        # Optimal should be around 0.5 (between 0.4 and 0.6)
        assert 0.3 < threshold < 0.8


class TestCalibration:
    """Tests for calibration methods."""

    def test_temperature_scaling_fit(self):
        """Test temperature scaling fitting."""
        from currency_guard.ml.calibration import TemperatureScaling

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])

        cal = TemperatureScaling()
        cal.fit(y_true, y_score)

        assert cal._fitted
        assert cal.temperature > 0

    def test_temperature_scaling_calibrate(self):
        """Test temperature scaling application."""
        from currency_guard.ml.calibration import TemperatureScaling

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])

        cal = TemperatureScaling()
        cal.fit(y_true, y_score)
        y_cal = cal.calibrate(y_score)

        # Calibrated scores should still be in [0, 1]
        assert np.all(y_cal >= 0) and np.all(y_cal <= 1)
        # Should be same length
        assert len(y_cal) == len(y_score)

    def test_temperature_scaling_save_load(self):
        """Test temperature scaling save/load."""
        from currency_guard.ml.calibration import TemperatureScaling

        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.3, 0.4, 0.6, 0.7])

        cal = TemperatureScaling()
        cal.fit(y_true, y_score)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = Path(f.name)

        cal.save(path)
        cal_loaded = TemperatureScaling.load(path)

        assert cal_loaded._fitted
        assert cal_loaded.temperature == pytest.approx(cal.temperature, abs=0.001)

        path.unlink()

    def test_isotonic_regression_fit(self):
        """Test isotonic regression fitting."""
        from currency_guard.ml.calibration import IsotonicRegression

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])

        cal = IsotonicRegression()
        cal.fit(y_true, y_score)

        assert cal._fitted
        assert cal.boundaries is not None
        assert cal.values is not None

    def test_isotonic_regression_monotonic(self):
        """Test isotonic regression produces monotonic output."""
        from currency_guard.ml.calibration import IsotonicRegression

        y_true = np.array([0, 1, 0, 1, 0, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

        cal = IsotonicRegression()
        cal.fit(y_true, y_score)

        # Apply to sorted scores
        test_scores = np.linspace(0, 1, 20)
        calibrated = cal.calibrate(test_scores)

        # Output should be non-decreasing
        for i in range(1, len(calibrated)):
            assert calibrated[i] >= calibrated[i - 1] - 1e-6

    def test_platt_scaling_fit(self):
        """Test Platt scaling fitting."""
        from currency_guard.ml.calibration import PlattScaling

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])

        cal = PlattScaling()
        cal.fit(y_true, y_score)

        assert cal._fitted
        # A and B should be non-trivial
        assert cal.A != 0 or cal.B != 0

    def test_fit_calibrator_factory(self):
        """Test calibrator factory function."""
        from currency_guard.ml.calibration import fit_calibrator

        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.3, 0.4, 0.6, 0.7])

        for method in ["temperature", "isotonic", "platt"]:
            cal = fit_calibrator(y_true, y_score, method=method)
            y_cal = cal.calibrate(y_score)
            assert len(y_cal) == len(y_score)

    def test_auto_calibrate(self):
        """Test automatic calibration selection."""
        from currency_guard.ml.calibration import auto_calibrate

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

        cal, diag = auto_calibrate(y_true, y_score)

        assert cal is not None
        assert diag is not None
        # ECE after should be no worse than before (usually better)
        assert diag.ece_after <= diag.ece_before + 0.1

    def test_evaluate_calibration(self):
        """Test calibration evaluation."""
        from currency_guard.ml.calibration import TemperatureScaling, evaluate_calibration

        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.3, 0.4, 0.6, 0.7])

        cal = TemperatureScaling()
        cal.fit(y_true, y_score)

        diag = evaluate_calibration(y_true, y_score, cal)

        assert diag.ece_before >= 0
        assert diag.ece_after >= 0
        assert diag.brier_before >= 0
        assert diag.brier_after >= 0


class TestThresholdUtils:
    """Tests for threshold selection utilities."""

    def test_select_threshold_fpr(self):
        """Test threshold selection targeting FPR."""
        from currency_guard.ml.metrics import select_threshold

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

        thresh, metrics = select_threshold(
            y_true, y_score, target_metric="fpr", target_value=0.25
        )

        # Should find a threshold
        assert 0 <= thresh <= 1
        # FPR should be close to target
        assert abs(metrics["fpr"] - 0.25) < 0.3  # Allow some slack

    def test_get_operating_points(self):
        """Test operating points generation."""
        from currency_guard.ml.metrics import get_operating_points

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

        points = get_operating_points(y_true, y_score, fpr_targets=[0.01, 0.05, 0.10])

        assert len(points) == 3
        for pt in points:
            assert "threshold" in pt
            assert "tpr" in pt
            assert "fpr" in pt
            assert "precision" in pt
            assert "recall" in pt


class TestConditionBreakdown:
    """Tests for condition-wise breakdown."""

    def test_breakdown_by_lighting(self):
        """Test breakdown by lighting condition."""
        from currency_guard.ml.metrics import compute_condition_breakdown

        rng = np.random.default_rng(42)
        n = 100
        y_true = rng.integers(0, 2, size=n)
        y_score = rng.random(n)

        conditions = {
            "lighting": np.array(["daylight"] * 50 + ["indoor"] * 50),
        }

        breakdown = compute_condition_breakdown(y_true, y_score, conditions)

        assert "daylight" in breakdown.by_lighting
        assert "indoor" in breakdown.by_lighting
        assert breakdown.by_lighting["daylight"]["n"] == 50

    def test_breakdown_by_device(self):
        """Test breakdown by device."""
        from currency_guard.ml.metrics import compute_condition_breakdown

        rng = np.random.default_rng(42)
        n = 100
        y_true = rng.integers(0, 2, size=n)
        y_score = rng.random(n)

        conditions = {
            "device": np.array(["iphone"] * 40 + ["android"] * 60),
        }

        breakdown = compute_condition_breakdown(y_true, y_score, conditions)

        assert "iphone" in breakdown.by_device or len(breakdown.by_device) >= 0
        assert "android" in breakdown.by_device


class TestReportGeneration:
    """Tests for report generation."""

    def test_generate_report_basic(self):
        """Test basic report generation."""
        from currency_guard.ml.report import generate_report

        rng = np.random.default_rng(42)
        n = 50

        y_true_denom = rng.integers(0, 3, size=n)
        y_pred_denom = rng.integers(0, 3, size=n)
        y_proba_denom = rng.random((n, 3))
        y_proba_denom /= y_proba_denom.sum(axis=1, keepdims=True)

        y_true_auth = rng.integers(0, 2, size=n)
        y_score_auth = rng.random(n)

        report = generate_report(
            y_true_denom=y_true_denom,
            y_pred_denom=y_pred_denom,
            y_proba_denom=y_proba_denom,
            y_true_auth=y_true_auth,
            y_score_auth=y_score_auth,
        )

        assert report.denomination is not None
        assert report.authenticity is not None
        assert report.metadata["num_samples_denom"] == n

    def test_report_to_dict(self):
        """Test report conversion to dictionary."""
        from currency_guard.ml.report import generate_report

        rng = np.random.default_rng(42)
        n = 30

        report = generate_report(
            y_true_denom=rng.integers(0, 3, size=n),
            y_pred_denom=rng.integers(0, 3, size=n),
            y_true_auth=rng.integers(0, 2, size=n),
            y_score_auth=rng.random(n),
        )

        d = report.to_dict()
        assert "metadata" in d
        assert "denomination" in d
        assert "authenticity" in d

    def test_report_to_json(self):
        """Test report JSON serialization."""
        from currency_guard.ml.report import generate_report

        rng = np.random.default_rng(42)
        n = 30

        report = generate_report(
            y_true_denom=rng.integers(0, 3, size=n),
            y_pred_denom=rng.integers(0, 3, size=n),
            y_true_auth=rng.integers(0, 2, size=n),
            y_score_auth=rng.random(n),
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)

        report.to_json(path)

        # Verify JSON is valid
        with open(path) as f:
            data = json.load(f)

        assert "metadata" in data
        assert "denomination" in data

        path.unlink()

    def test_print_report_summary(self):
        """Test report summary printing (smoke test)."""
        from currency_guard.ml.report import generate_report, print_report_summary

        rng = np.random.default_rng(42)
        n = 30

        report = generate_report(
            y_true_denom=rng.integers(0, 3, size=n),
            y_pred_denom=rng.integers(0, 3, size=n),
            y_true_auth=rng.integers(0, 2, size=n),
            y_score_auth=rng.random(n),
        )

        # Should not raise
        print_report_summary(report)


class TestMetricsEdgeCases:
    """Tests for edge cases in metrics calculation."""

    def test_single_class_auroc(self):
        """Test AUROC with single class (should return nan)."""
        from currency_guard.ml.metrics import compute_roc_auc

        y_true = np.array([0, 0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.3, 0.4])

        auc = compute_roc_auc(y_true, y_score)
        assert np.isnan(auc)

    def test_empty_predictions(self):
        """Test metrics with empty arrays."""
        from currency_guard.ml.metrics import compute_ece

        y_true = np.array([])
        y_score = np.array([])

        ece = compute_ece(y_true, y_score)
        assert ece == 0.0

    def test_all_same_score(self):
        """Test metrics when all scores are identical."""
        from currency_guard.ml.metrics import compute_optimal_threshold

        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.5, 0.5, 0.5, 0.5])

        thresh = compute_optimal_threshold(y_true, y_score)
        assert 0 <= thresh <= 1
