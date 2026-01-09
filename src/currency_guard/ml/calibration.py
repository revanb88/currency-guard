"""Score calibration utilities for authenticity scoring.

This module provides:
  - Temperature scaling calibration
  - Isotonic regression calibration
  - Platt scaling (logistic calibration)
  - Calibration diagnostics and visualization data

All calibrators work with numpy arrays, no sklearn dependency.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Calibrator(Protocol):
    """Protocol for score calibrators."""

    def fit(self, y_true: np.ndarray, y_score: np.ndarray) -> None:
        """Fit calibrator to validation data."""
        ...

    def calibrate(self, y_score: np.ndarray) -> np.ndarray:
        """Apply calibration to scores."""
        ...


@dataclass
class CalibrationDiagnostics:
    """Diagnostics for calibration quality.

    Attributes:
        ece_before: ECE before calibration.
        ece_after: ECE after calibration.
        brier_before: Brier score before calibration.
        brier_after: Brier score after calibration.
        reliability_diagram: Data for reliability diagram.
        temperature: Temperature parameter (for temp scaling).
    """

    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    reliability_diagram: dict | None = None
    temperature: float | None = None

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "ece_before": round(self.ece_before, 4),
            "ece_after": round(self.ece_after, 4),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "reliability_diagram": self.reliability_diagram,
            "temperature": round(self.temperature, 4) if self.temperature else None,
        }


# ---------------------------------------------------------------------------
# Temperature Scaling
# ---------------------------------------------------------------------------


class TemperatureScaling:
    """Temperature scaling calibration.

    Scales logits by a learned temperature parameter T.
    Calibrated probability: softmax(logits / T)

    For binary case: sigmoid(logit / T)

    Attributes:
        temperature: Learned temperature parameter (default 1.0).
    """

    def __init__(self, temperature: float = 1.0):
        """Initialize with default temperature."""
        self.temperature = temperature
        self._fitted = False

    def fit(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        lr: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        """Fit temperature parameter using negative log-likelihood.

        Args:
            y_true: True binary labels (0 or 1).
            y_score: Predicted probabilities in [0, 1].
            lr: Learning rate for optimization.
            max_iter: Maximum iterations.
            tol: Convergence tolerance.
        """
        y_true = y_true.astype(np.float64)
        y_score = np.clip(y_score.astype(np.float64), 1e-8, 1 - 1e-8)

        # Convert probabilities to logits
        logits = np.log(y_score / (1 - y_score))

        # Initialize temperature
        T = 1.0

        # Optimize temperature using gradient descent
        prev_loss = float("inf")

        for iteration in range(max_iter):
            # Compute calibrated probabilities
            scaled_logits = logits / T
            probs = 1 / (1 + np.exp(-scaled_logits))
            probs = np.clip(probs, 1e-8, 1 - 1e-8)

            # Compute NLL loss
            loss = -np.mean(
                y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs)
            )

            # Check convergence
            if abs(prev_loss - loss) < tol:
                log.debug(f"Temperature scaling converged at iteration {iteration}")
                break
            prev_loss = loss

            # Compute gradient: d(NLL)/dT
            grad = np.mean(
                (probs - y_true) * (-logits / (T * T))
            )

            # Update temperature (constrain to positive)
            T = max(0.1, T - lr * grad)

        self.temperature = float(T)
        self._fitted = True
        log.info(f"Temperature scaling fitted: T={self.temperature:.4f}")

    def calibrate(self, y_score: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to probabilities.

        Args:
            y_score: Predicted probabilities in [0, 1].

        Returns:
            Calibrated probabilities.
        """
        if not self._fitted:
            log.warning("TemperatureScaling not fitted, returning uncalibrated scores")
            return y_score

        y_score = np.clip(y_score.astype(np.float64), 1e-8, 1 - 1e-8)
        logits = np.log(y_score / (1 - y_score))
        scaled_logits = logits / self.temperature
        calibrated = 1 / (1 + np.exp(-scaled_logits))
        return calibrated.astype(np.float32)

    def save(self, path: Path) -> None:
        """Save calibrator to file."""
        path.write_bytes(pickle.dumps({"temperature": self.temperature, "fitted": self._fitted}))
        log.info(f"Saved TemperatureScaling to {path}")

    @classmethod
    def load(cls, path: Path) -> "TemperatureScaling":
        """Load calibrator from file."""
        data = pickle.loads(path.read_bytes())
        cal = cls(temperature=data["temperature"])
        cal._fitted = data["fitted"]
        return cal


# ---------------------------------------------------------------------------
# Isotonic Regression
# ---------------------------------------------------------------------------


class IsotonicRegression:
    """Isotonic regression calibration.

    Learns a monotonically increasing mapping from predicted scores
    to calibrated probabilities using the pool adjacent violators algorithm.

    Attributes:
        boundaries: Score boundaries for isotonic function.
        values: Calibrated values for each bin.
    """

    def __init__(self):
        """Initialize isotonic calibrator."""
        self.boundaries: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self._fitted = False

    def fit(self, y_true: np.ndarray, y_score: np.ndarray) -> None:
        """Fit isotonic regression using pool adjacent violators.

        Args:
            y_true: True binary labels (0 or 1).
            y_score: Predicted probabilities.
        """
        y_true = y_true.astype(np.float64)
        y_score = y_score.astype(np.float64)

        # Sort by score
        order = np.argsort(y_score)
        y_score_sorted = y_score[order]
        y_true_sorted = y_true[order]

        # Pool adjacent violators algorithm
        n = len(y_true_sorted)
        isotonic_values = y_true_sorted.copy()
        weights = np.ones(n, dtype=np.float64)

        # Keep track of block bounds
        blocks_start = np.arange(n, dtype=np.int64)
        blocks_end = np.arange(n, dtype=np.int64)

        i = 0
        while i < n - 1:
            # Check if current block violates monotonicity
            if isotonic_values[i] > isotonic_values[i + 1]:
                # Merge blocks
                combined_value = (
                    isotonic_values[i] * weights[i] + isotonic_values[i + 1] * weights[i + 1]
                ) / (weights[i] + weights[i + 1])

                isotonic_values[i] = combined_value
                weights[i] += weights[i + 1]
                blocks_end[i] = blocks_end[i + 1]

                # Remove merged block
                isotonic_values = np.delete(isotonic_values, i + 1)
                weights = np.delete(weights, i + 1)
                blocks_start = np.delete(blocks_start, i + 1)
                blocks_end = np.delete(blocks_end, i + 1)
                n -= 1

                # Go back to check previous block
                if i > 0:
                    i -= 1
            else:
                i += 1

        # Store boundaries and values
        self.boundaries = np.zeros(len(isotonic_values) + 1, dtype=np.float64)
        self.values = np.zeros(len(isotonic_values), dtype=np.float64)

        self.boundaries[0] = 0.0
        for i, (start, end, val) in enumerate(zip(blocks_start, blocks_end, isotonic_values)):
            if i == len(isotonic_values) - 1:
                self.boundaries[i + 1] = 1.0
            else:
                # Use midpoint between blocks
                self.boundaries[i + 1] = (
                    y_score_sorted[int(end)] + y_score_sorted[int(blocks_start[i + 1])]
                ) / 2
            self.values[i] = val

        self._fitted = True
        log.info(f"Isotonic regression fitted with {len(self.values)} blocks")

    def calibrate(self, y_score: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration to probabilities.

        Args:
            y_score: Predicted probabilities in [0, 1].

        Returns:
            Calibrated probabilities.
        """
        if not self._fitted or self.boundaries is None:
            log.warning("IsotonicRegression not fitted, returning uncalibrated scores")
            return y_score

        y_score = y_score.astype(np.float64)
        calibrated = np.zeros_like(y_score)

        for i in range(len(y_score)):
            # Find which bin the score falls into
            bin_idx = np.searchsorted(self.boundaries, y_score[i], side="right") - 1
            bin_idx = np.clip(bin_idx, 0, len(self.values) - 1)
            calibrated[i] = self.values[bin_idx]

        return calibrated.astype(np.float32)

    def save(self, path: Path) -> None:
        """Save calibrator to file."""
        path.write_bytes(pickle.dumps({
            "boundaries": self.boundaries,
            "values": self.values,
            "fitted": self._fitted,
        }))
        log.info(f"Saved IsotonicRegression to {path}")

    @classmethod
    def load(cls, path: Path) -> "IsotonicRegression":
        """Load calibrator from file."""
        data = pickle.loads(path.read_bytes())
        cal = cls()
        cal.boundaries = data["boundaries"]
        cal.values = data["values"]
        cal._fitted = data["fitted"]
        return cal


# ---------------------------------------------------------------------------
# Platt Scaling (Logistic Calibration)
# ---------------------------------------------------------------------------


class PlattScaling:
    """Platt scaling (logistic regression) calibration.

    Fits a sigmoid: P(y=1|s) = 1 / (1 + exp(A*s + B))

    Attributes:
        A: Scale parameter.
        B: Shift parameter.
    """

    def __init__(self, A: float = 1.0, B: float = 0.0):
        """Initialize Platt calibrator."""
        self.A = A
        self.B = B
        self._fitted = False

    def fit(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        lr: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        """Fit Platt scaling parameters.

        Args:
            y_true: True binary labels.
            y_score: Predicted probabilities or scores.
            lr: Learning rate.
            max_iter: Maximum iterations.
            tol: Convergence tolerance.
        """
        y_true = y_true.astype(np.float64)
        y_score = y_score.astype(np.float64)

        # Target transform (Platt's smoothing)
        n_pos = y_true.sum()
        n_neg = len(y_true) - n_pos
        target = np.where(
            y_true == 1,
            (n_pos + 1) / (n_pos + 2),
            1 / (n_neg + 2),
        )

        # Initialize parameters
        A, B = 0.0, 0.0
        prev_loss = float("inf")

        for iteration in range(max_iter):
            # Compute predictions
            logits = A * y_score + B
            probs = 1 / (1 + np.exp(-logits))
            probs = np.clip(probs, 1e-8, 1 - 1e-8)

            # Compute loss
            loss = -np.mean(
                target * np.log(probs) + (1 - target) * np.log(1 - probs)
            )

            if abs(prev_loss - loss) < tol:
                log.debug(f"Platt scaling converged at iteration {iteration}")
                break
            prev_loss = loss

            # Compute gradients
            error = probs - target
            grad_A = np.mean(error * y_score)
            grad_B = np.mean(error)

            # Update parameters
            A -= lr * grad_A
            B -= lr * grad_B

        self.A = float(A)
        self.B = float(B)
        self._fitted = True
        log.info(f"Platt scaling fitted: A={self.A:.4f}, B={self.B:.4f}")

    def calibrate(self, y_score: np.ndarray) -> np.ndarray:
        """Apply Platt scaling to scores.

        Args:
            y_score: Predicted probabilities or scores.

        Returns:
            Calibrated probabilities.
        """
        if not self._fitted:
            log.warning("PlattScaling not fitted, returning uncalibrated scores")
            return y_score

        logits = self.A * y_score.astype(np.float64) + self.B
        calibrated = 1 / (1 + np.exp(-logits))
        return calibrated.astype(np.float32)

    def save(self, path: Path) -> None:
        """Save calibrator to file."""
        path.write_bytes(pickle.dumps({"A": self.A, "B": self.B, "fitted": self._fitted}))
        log.info(f"Saved PlattScaling to {path}")

    @classmethod
    def load(cls, path: Path) -> "PlattScaling":
        """Load calibrator from file."""
        data = pickle.loads(path.read_bytes())
        cal = cls(A=data["A"], B=data["B"])
        cal._fitted = data["fitted"]
        return cal


# ---------------------------------------------------------------------------
# Calibration Utilities
# ---------------------------------------------------------------------------


def fit_calibrator(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "temperature",
) -> TemperatureScaling | IsotonicRegression | PlattScaling:
    """Fit a calibrator using the specified method.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        method: Calibration method ("temperature", "isotonic", "platt").

    Returns:
        Fitted calibrator.
    """
    if method == "temperature":
        cal = TemperatureScaling()
    elif method == "isotonic":
        cal = IsotonicRegression()
    elif method == "platt":
        cal = PlattScaling()
    else:
        raise ValueError(f"Unknown calibration method: {method}")

    cal.fit(y_true, y_score)
    return cal


def evaluate_calibration(
    y_true: np.ndarray,
    y_score: np.ndarray,
    calibrator: TemperatureScaling | IsotonicRegression | PlattScaling,
    n_bins: int = 10,
) -> CalibrationDiagnostics:
    """Evaluate calibration quality before and after calibration.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores (uncalibrated).
        calibrator: Fitted calibrator.
        n_bins: Number of bins for ECE calculation.

    Returns:
        CalibrationDiagnostics with before/after metrics.
    """
    from currency_guard.ml.metrics import compute_ece

    y_true = y_true.astype(np.float64)
    y_score_cal = calibrator.calibrate(y_score)

    # ECE
    ece_before = compute_ece(y_true, y_score, n_bins=n_bins)
    ece_after = compute_ece(y_true, y_score_cal, n_bins=n_bins)

    # Brier
    brier_before = float(np.mean((y_score - y_true) ** 2))
    brier_after = float(np.mean((y_score_cal - y_true) ** 2))

    # Reliability diagram data
    reliability = compute_reliability_diagram(y_true, y_score_cal, n_bins=n_bins)

    # Temperature (if applicable)
    temp = getattr(calibrator, "temperature", None)

    return CalibrationDiagnostics(
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=brier_before,
        brier_after=brier_after,
        reliability_diagram=reliability,
        temperature=temp,
    )


def compute_reliability_diagram(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Compute data for reliability diagram.

    Args:
        y_true: True binary labels.
        y_score: Predicted probabilities.
        n_bins: Number of bins.

    Returns:
        Dictionary with 'bin_edges', 'mean_predicted', 'mean_actual', 'counts'.
    """
    y_true = y_true.astype(np.float64)
    y_score = y_score.astype(np.float64)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    mean_predicted = []
    mean_actual = []
    counts = []

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_score >= bin_edges[i]) & (y_score <= bin_edges[i + 1])
        else:
            mask = (y_score >= bin_edges[i]) & (y_score < bin_edges[i + 1])

        n = mask.sum()
        counts.append(int(n))

        if n > 0:
            mean_predicted.append(float(y_score[mask].mean()))
            mean_actual.append(float(y_true[mask].mean()))
        else:
            mean_predicted.append(float(bin_edges[i] + bin_edges[i + 1]) / 2)
            mean_actual.append(0.0)

    return {
        "bin_edges": bin_edges.tolist(),
        "mean_predicted": mean_predicted,
        "mean_actual": mean_actual,
        "counts": counts,
    }


def auto_calibrate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    methods: list[str] | None = None,
) -> tuple[TemperatureScaling | IsotonicRegression | PlattScaling, CalibrationDiagnostics]:
    """Automatically select and fit the best calibration method.

    Args:
        y_true: True binary labels.
        y_score: Predicted scores.
        methods: Methods to try (default: all three).

    Returns:
        Tuple of (best_calibrator, diagnostics).
    """
    methods = methods or ["temperature", "isotonic", "platt"]

    best_calibrator = None
    best_diagnostics = None
    best_ece = float("inf")

    for method in methods:
        try:
            cal = fit_calibrator(y_true, y_score, method)
            diag = evaluate_calibration(y_true, y_score, cal)

            if diag.ece_after < best_ece:
                best_ece = diag.ece_after
                best_calibrator = cal
                best_diagnostics = diag
        except Exception as e:
            log.warning(f"Calibration method {method} failed: {e}")

    if best_calibrator is None:
        # Fallback to no calibration
        best_calibrator = TemperatureScaling(temperature=1.0)
        best_calibrator._fitted = True
        best_diagnostics = CalibrationDiagnostics(
            ece_before=0.0,
            ece_after=0.0,
            brier_before=0.0,
            brier_after=0.0,
        )

    return best_calibrator, best_diagnostics
