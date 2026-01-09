"""Concrete DenomClassifier implementations.

This module provides:
  - BaselineDenomClassifier: Uses trained sklearn/numpy pipeline.
  - CNNDenomClassifier: Uses trained PyTorch CNN (requires torch).
  - StubDenomClassifier: Random predictions for testing.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.core.interfaces import DenomClassifier
from currency_guard.core.schemas import DenomResult, DetectionResult
from currency_guard.ml.features import featurize_rgb01


class BaselineDenomClassifier(DenomClassifier):
    """Denomination classifier using the trained baseline pipeline.

    Wraps the sklearn-style pipeline (StandardScaler + SoftmaxClassifier)
    trained on synthetic/real data.
    """

    def __init__(
        self,
        model: Any,
        denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        currency_code: str = "INR",
    ):
        """Initialize the classifier with a trained model.

        Args:
            model: Trained pipeline with predict() and predict_proba() methods.
            denominations: Tuple of denomination values in class order.
            currency_code: ISO 4217 currency code.
        """
        self._model = model
        self._denominations = denominations
        self._currency = currency_code

    @classmethod
    def from_pickle(
        cls,
        path: Path,
        denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        currency_code: str = "INR",
    ) -> "BaselineDenomClassifier":
        """Load classifier from pickle file.

        Args:
            path: Path to .pkl file containing trained pipeline.
            denominations: Denomination values in class order.
            currency_code: ISO 4217 currency code.

        Returns:
            Initialized classifier.
        """
        model = pickle.loads(path.read_bytes())
        return cls(model, denominations, currency_code)

    def classify(self, detection: DetectionResult) -> DenomResult:
        """Classify the denomination of a detected note.

        Args:
            detection: Detection result with cropped note image.

        Returns:
            DenomResult with predicted denomination and confidence.

        Raises:
            ValueError: If detection.detected is False or cropped_rgb is None.
        """
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot classify: no detected note image")

        # Extract features from cropped image
        features = featurize_rgb01(detection.cropped_rgb)
        features = features.reshape(1, -1).astype(np.float32)

        # Get predictions
        pred_idx = self._model.predict(features)[0]
        proba = self._model.predict_proba(features)[0]

        # Map to denomination
        if isinstance(pred_idx, (int, np.integer)):
            denom = self._denominations[int(pred_idx)] if pred_idx < len(self._denominations) else 0
        else:
            denom = int(pred_idx)

        confidence = float(np.max(proba))

        # Build top-K
        sorted_idx = np.argsort(proba)[::-1]
        top_k = tuple(
            (self._denominations[i] if i < len(self._denominations) else 0, float(proba[i]))
            for i in sorted_idx[:3]
        )

        return DenomResult(
            denomination=denom,
            currency_code=self._currency,
            confidence=confidence,
            top_k=top_k,
        )

    @property
    def supported_denominations(self) -> tuple[int, ...]:
        return self._denominations

    @property
    def currency_code(self) -> str:
        return self._currency

    @property
    def name(self) -> str:
        return "BaselineDenomClassifier"


class StubDenomClassifier(DenomClassifier):
    """Stub classifier that returns random predictions for testing."""

    def __init__(
        self,
        denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        currency_code: str = "INR",
        seed: int = 42,
    ):
        self._denominations = denominations
        self._currency = currency_code
        self._rng = np.random.default_rng(seed)

    def classify(self, detection: DetectionResult) -> DenomResult:
        """Return random denomination for testing."""
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot classify: no detected note image")

        # Random prediction
        idx = self._rng.integers(0, len(self._denominations))
        denom = self._denominations[idx]

        # Random confidence
        proba = self._rng.dirichlet(np.ones(len(self._denominations)))
        proba[idx] = max(proba)  # Ensure selected has highest prob

        top_k = tuple(
            (self._denominations[i], float(proba[i]))
            for i in np.argsort(proba)[::-1][:3]
        )

        return DenomResult(
            denomination=denom,
            currency_code=self._currency,
            confidence=float(np.max(proba)),
            top_k=top_k,
        )

    @property
    def supported_denominations(self) -> tuple[int, ...]:
        return self._denominations

    @property
    def currency_code(self) -> str:
        return self._currency

    @property
    def name(self) -> str:
        return "StubDenomClassifier"


class CNNDenomClassifier(DenomClassifier):
    """Denomination classifier using PyTorch CNN.

    Requires torch: pip install torch torchvision
    """

    def __init__(
        self,
        model: Any,
        denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        currency_code: str = "INR",
        device: str = "cpu",
    ):
        """Initialize the CNN classifier.

        Args:
            model: Trained DenomCNN model.
            denominations: Denomination values in class order.
            currency_code: ISO 4217 currency code.
            device: Inference device ("cpu" or "cuda").
        """
        self._model = model
        self._denominations = denominations
        self._currency = currency_code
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
        denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        currency_code: str = "INR",
        device: str = "cpu",
    ) -> "CNNDenomClassifier":
        """Load classifier from PyTorch checkpoint.

        Args:
            path: Path to .pt checkpoint file.
            denominations: Denomination values in class order.
            currency_code: ISO 4217 currency code.
            device: Inference device.

        Returns:
            Initialized classifier.
        """
        from currency_guard.ml.cnn_models import load_denom_model

        model = load_denom_model(path, device=device)
        return cls(model, denominations, currency_code, device)

    def classify(self, detection: DetectionResult) -> DenomResult:
        """Classify the denomination using CNN.

        Args:
            detection: Detection result with cropped note image.

        Returns:
            DenomResult with predicted denomination and confidence.
        """
        if not detection.detected or detection.cropped_rgb is None:
            raise ValueError("Cannot classify: no detected note image")

        # Prepare input tensor: (H, W, C) -> (1, C, H, W)
        img = detection.cropped_rgb
        if img.dtype != np.float32:
            img = img.astype(np.float32)

        tensor = self._torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
        tensor = tensor.to(self._device)

        # Inference
        with self._torch.no_grad():
            logits = self._model(tensor)
            proba = self._torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(proba))
        denom = self._denominations[pred_idx] if pred_idx < len(self._denominations) else 0
        confidence = float(proba[pred_idx])

        # Top-K
        sorted_idx = np.argsort(proba)[::-1]
        top_k = tuple(
            (self._denominations[i] if i < len(self._denominations) else 0, float(proba[i]))
            for i in sorted_idx[:3]
        )

        return DenomResult(
            denomination=denom,
            currency_code=self._currency,
            confidence=confidence,
            top_k=top_k,
        )

    @property
    def supported_denominations(self) -> tuple[int, ...]:
        return self._denominations

    @property
    def currency_code(self) -> str:
        return self._currency

    @property
    def name(self) -> str:
        return "CNNDenomClassifier"
