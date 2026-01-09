"""Concrete AuthenticityScorer implementations.

This module provides:
  - BaselineAuthenticityScorer: Uses trained binary classifier pipeline.
  - CNNAuthenticityScorer: Uses trained PyTorch CNN (requires torch).
  - HeuristicAuthenticityScorer: Rule-based scoring using image statistics.
  - StubAuthenticityScorer: Fixed scores for testing.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.core.interfaces import AuthenticityScorer
from currency_guard.core.schemas import (
    AuthScoreResult,
    CounterfeitIndicator,
    CounterfeitReason,
    DetectionResult,
)
from currency_guard.ml.features import featurize_rgb01


class BaselineAuthenticityScorer(AuthenticityScorer):
    """Authenticity scorer using the trained binary classifier pipeline.

    Wraps the sklearn-style pipeline (StandardScaler + LogisticBinaryClassifier)
    trained to predict counterfeit probability.
    """

    def __init__(self, model: Any, risk_threshold: float = 0.5):
        """Initialize the scorer with a trained model.

        Args:
            model: Trained pipeline with predict_proba() method.
            risk_threshold: Threshold for is_authentic (risk < threshold).
        """
        self._model = model
        self._threshold = risk_threshold

    @classmethod
    def from_pickle(cls, path: Path, risk_threshold: float = 0.5) -> "BaselineAuthenticityScorer":
        """Load scorer from pickle file.

        Args:
            path: Path to .pkl file containing trained pipeline.
            risk_threshold: Threshold for is_authentic.

        Returns:
            Initialized scorer.
        """
        model = pickle.loads(path.read_bytes())
        return cls(model, risk_threshold)

    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Score the counterfeit risk of a detected note.

        Args:
            detection: Detection result with cropped note image.

        Returns:
            AuthScoreResult with risk score and reasons.

        Raises:
            ValueError: If detection.detected is False or cropped_rgb is None.
        """
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot score: no detected note image")

        # Extract features
        features = featurize_rgb01(detection.cropped_rgb)
        features = features.reshape(1, -1).astype(np.float32)

        # Get counterfeit probability
        proba = self._model.predict_proba(features)[0]
        risk_score = float(proba[1]) if len(proba) > 1 else float(proba[0])

        # Determine authenticity
        is_authentic = risk_score < self._threshold

        # Generate reasons if risk is elevated
        reasons: list[CounterfeitReason] = []
        if risk_score > 0.3:
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.TEXTURE_ANOMALY,
                    severity=min(risk_score, 1.0),
                    description="Texture patterns differ from expected authentic note",
                )
            )

        return AuthScoreResult(
            risk_score=risk_score,
            is_authentic=is_authentic,
            confidence=1.0 - abs(risk_score - 0.5) * 2,  # Higher when closer to threshold
            reasons=tuple(reasons),
        )

    @property
    def risk_threshold(self) -> float:
        return self._threshold

    @property
    def name(self) -> str:
        return "BaselineAuthenticityScorer"


class HeuristicAuthenticityScorer(AuthenticityScorer):
    """Rule-based authenticity scorer using image statistics.

    Analyzes:
      - Color distribution consistency
      - Texture uniformity
      - Edge sharpness (proxy for print quality)

    This is a fallback when no trained model is available.
    """

    def __init__(self, risk_threshold: float = 0.5):
        self._threshold = risk_threshold

    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Score authenticity using heuristic rules."""
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot score: no detected note image")

        img = detection.cropped_rgb
        reasons: list[CounterfeitReason] = []
        risk_components: list[float] = []

        # Check 1: Color saturation (authentic notes have consistent saturation)
        saturation = self._compute_saturation(img)
        if saturation < 0.1:
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.COLOR_MISMATCH,
                    severity=0.6,
                    description="Color saturation unusually low",
                )
            )
            risk_components.append(0.4)

        # Check 2: Texture variance (authentic notes have characteristic texture)
        texture_var = self._compute_texture_variance(img)
        if texture_var < 0.001:
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.TEXTURE_ANOMALY,
                    severity=0.7,
                    description="Texture appears unusually uniform (possible scan/print)",
                )
            )
            risk_components.append(0.5)

        # Check 3: Edge sharpness (authentic notes have sharp microprint)
        edge_score = self._compute_edge_score(img)
        if edge_score < 0.05:
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.BLURRED_MICROPRINT,
                    severity=0.5,
                    description="Fine details appear blurred",
                )
            )
            risk_components.append(0.3)

        # Aggregate risk
        risk_score = min(1.0, sum(risk_components))
        is_authentic = risk_score < self._threshold

        return AuthScoreResult(
            risk_score=risk_score,
            is_authentic=is_authentic,
            confidence=0.6,  # Heuristics have lower confidence
            reasons=tuple(reasons),
        )

    def _compute_saturation(self, img: np.ndarray) -> float:
        """Compute average saturation of the image."""
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        max_rgb = np.maximum(np.maximum(r, g), b)
        min_rgb = np.minimum(np.minimum(r, g), b)
        chroma = max_rgb - min_rgb
        saturation = np.where(max_rgb > 0, chroma / (max_rgb + 1e-8), 0)
        return float(np.mean(saturation))

    def _compute_texture_variance(self, img: np.ndarray) -> float:
        """Compute texture variance using gradient magnitude."""
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        dy = np.diff(gray, axis=0)
        dx = np.diff(gray, axis=1)
        return float(np.var(dy) + np.var(dx))

    def _compute_edge_score(self, img: np.ndarray) -> float:
        """Compute edge sharpness score."""
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        # Simple Laplacian approximation
        laplacian = (
            np.abs(np.diff(np.diff(gray, axis=0), axis=0)).mean()
            + np.abs(np.diff(np.diff(gray, axis=1), axis=1)).mean()
        )
        return float(laplacian)

    @property
    def risk_threshold(self) -> float:
        return self._threshold

    @property
    def name(self) -> str:
        return "HeuristicAuthenticityScorer"


class StubAuthenticityScorer(AuthenticityScorer):
    """Stub scorer that returns fixed low risk for testing."""

    def __init__(self, fixed_risk: float = 0.05, risk_threshold: float = 0.5):
        self._fixed_risk = fixed_risk
        self._threshold = risk_threshold

    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Return fixed low risk score."""
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot score: no detected note image")

        return AuthScoreResult(
            risk_score=self._fixed_risk,
            is_authentic=self._fixed_risk < self._threshold,
            confidence=0.99,
            reasons=(),
        )

    @property
    def risk_threshold(self) -> float:
        return self._threshold

    @property
    def name(self) -> str:
        return f"StubAuthenticityScorer(risk={self._fixed_risk})"


class CNNAuthenticityScorer(AuthenticityScorer):
    """Authenticity scorer using PyTorch CNN.

    Requires torch: pip install torch torchvision
    """

    def __init__(
        self,
        model: Any,
        risk_threshold: float = 0.5,
        device: str = "cpu",
    ):
        """Initialize the CNN scorer.

        Args:
            model: Trained AuthCNN model.
            risk_threshold: Threshold for is_authentic (risk < threshold).
            device: Inference device ("cpu" or "cuda").
        """
        self._model = model
        self._threshold = risk_threshold
        self._device = device

        # Import torch for inference
        try:
            import torch
            self._torch = torch
        except ImportError as e:
            raise ImportError("PyTorch required. Install: pip install torch") from e

        self._model.eval()
        self._model.to(device)

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        risk_threshold: float = 0.5,
        device: str = "cpu",
    ) -> "CNNAuthenticityScorer":
        """Load scorer from PyTorch checkpoint.

        Args:
            path: Path to .pt checkpoint file.
            risk_threshold: Threshold for is_authentic.
            device: Inference device.

        Returns:
            Initialized scorer.
        """
        from currency_guard.ml.cnn_models import load_auth_model

        model = load_auth_model(path, device=device)
        return cls(model, risk_threshold, device)

    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Score counterfeit risk using CNN.

        Args:
            detection: Detection result with cropped note image.

        Returns:
            AuthScoreResult with risk score and reasons.
        """
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot score: no detected note image")

        # Prepare input tensor: (H, W, C) -> (1, C, H, W)
        img = detection.cropped_rgb
        if img.dtype != np.float32:
            img = img.astype(np.float32)

        tensor = self._torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
        tensor = tensor.to(self._device)

        # Inference
        with self._torch.no_grad():
            risk_score = float(self._model(tensor).squeeze().cpu().numpy())

        is_authentic = risk_score < self._threshold

        # Generate reasons if risk is elevated
        reasons: list[CounterfeitReason] = []
        if risk_score > 0.3:
            severity = min(risk_score, 1.0)
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.TEXTURE_ANOMALY,
                    severity=severity,
                    description="CNN detected texture anomalies suggesting possible counterfeit",
                )
            )
        if risk_score > 0.5:
            reasons.append(
                CounterfeitReason(
                    indicator=CounterfeitIndicator.COLOR_MISMATCH,
                    severity=min(risk_score, 1.0),
                    description="Color patterns differ from expected authentic note",
                )
            )

        # Confidence: higher when prediction is more certain (further from 0.5)
        confidence = 1.0 - 2 * abs(risk_score - 0.5)

        return AuthScoreResult(
            risk_score=risk_score,
            is_authentic=is_authentic,
            confidence=confidence,
            reasons=tuple(reasons),
        )

    @property
    def risk_threshold(self) -> float:
        return self._threshold

    @property
    def name(self) -> str:
        return "CNNAuthenticityScorer"
