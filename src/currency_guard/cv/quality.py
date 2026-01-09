"""Concrete QualityGate implementations.

This module provides:
  - BasicQualityGate: Checks for blur, lighting, and resolution issues.
  - StubQualityGate: No-op for testing.
"""

from __future__ import annotations

import numpy as np

from currency_guard.core.interfaces import QualityGate
from currency_guard.core.schemas import (
    DetectionResult,
    FrameInput,
    QualityIssue,
    QualityWarning,
)


class BasicQualityGate(QualityGate):
    """Basic quality assessment using image statistics.

    Checks for:
      - Blur (low variance in Laplacian)
      - Low light (low mean brightness)
      - Overexposure (high saturation percentage)
      - Low resolution (image too small)
      - Partial note (detection bbox near edges)
    """

    def __init__(
        self,
        blur_threshold: float = 0.002,
        low_light_threshold: float = 0.15,
        overexposure_threshold: float = 0.3,
        min_resolution: tuple[int, int] = (100, 50),
        edge_margin_ratio: float = 0.05,
    ):
        """Initialize the quality gate.

        Args:
            blur_threshold: Laplacian variance below this is blurry.
            low_light_threshold: Mean brightness below this is low light.
            overexposure_threshold: Fraction of saturated pixels above this is overexposed.
            min_resolution: Minimum (width, height) in pixels.
            edge_margin_ratio: Fraction of image size for edge detection.
        """
        self._blur_threshold = blur_threshold
        self._low_light_threshold = low_light_threshold
        self._overexposure_threshold = overexposure_threshold
        self._min_resolution = min_resolution
        self._edge_margin_ratio = edge_margin_ratio

    def assess(
        self, frame: FrameInput, detection: DetectionResult | None = None
    ) -> list[QualityWarning]:
        """Assess the quality of the input frame.

        Args:
            frame: Raw camera frame input.
            detection: Optional detection result for region-specific checks.

        Returns:
            List of quality warnings (empty if quality is acceptable).
        """
        warnings: list[QualityWarning] = []
        img = frame.rgb  # (H, W, 3), float32 [0, 1]

        # Check resolution
        h, w = img.shape[:2]
        if w < self._min_resolution[0] or h < self._min_resolution[1]:
            warnings.append(
                QualityWarning(
                    issue=QualityIssue.LOW_RESOLUTION,
                    severity=0.8,
                    message=f"Image resolution too low ({w}x{h}), minimum {self._min_resolution[0]}x{self._min_resolution[1]}",
                )
            )

        # Convert to grayscale for analysis
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

        # Check blur using Laplacian variance
        blur_score = self._compute_blur_score(gray)
        if blur_score < self._blur_threshold:
            severity = min(1.0, (self._blur_threshold - blur_score) / self._blur_threshold)
            warnings.append(
                QualityWarning(
                    issue=QualityIssue.BLUR,
                    severity=severity,
                    message="Image appears blurry, hold camera steady",
                )
            )

        # Check lighting
        mean_brightness = float(np.mean(gray))
        if mean_brightness < self._low_light_threshold:
            severity = min(1.0, (self._low_light_threshold - mean_brightness) / self._low_light_threshold)
            warnings.append(
                QualityWarning(
                    issue=QualityIssue.LOW_LIGHT,
                    severity=severity,
                    message="Image too dark, move to better lighting",
                )
            )

        # Check overexposure
        saturated_fraction = float(np.mean(gray > 0.95))
        if saturated_fraction > self._overexposure_threshold:
            severity = min(1.0, saturated_fraction)
            warnings.append(
                QualityWarning(
                    issue=QualityIssue.OVEREXPOSED,
                    severity=severity,
                    message="Image overexposed, reduce lighting or adjust angle",
                )
            )

        # Check for partial note (if detection available)
        if detection is not None and detection.bbox is not None:
            bbox = detection.bbox
            margin_x = int(w * self._edge_margin_ratio)
            margin_y = int(h * self._edge_margin_ratio)

            near_edge = (
                bbox.x < margin_x
                or bbox.y < margin_y
                or bbox.x2 > w - margin_x
                or bbox.y2 > h - margin_y
            )

            if near_edge:
                warnings.append(
                    QualityWarning(
                        issue=QualityIssue.PARTIAL_NOTE,
                        severity=0.6,
                        message="Note may be partially outside frame, center the note",
                    )
                )

        return warnings

    def _compute_blur_score(self, gray: np.ndarray) -> float:
        """Compute blur score using Laplacian variance."""
        # Simple Laplacian approximation
        h, w = gray.shape
        if h < 3 or w < 3:
            return 0.0

        # Laplacian kernel approximation
        laplacian = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4 * gray[1:-1, 1:-1]
        )
        return float(np.var(laplacian))

    @property
    def name(self) -> str:
        return "BasicQualityGate"


class StubQualityGate(QualityGate):
    """Stub quality gate that always passes (no warnings)."""

    def assess(
        self, frame: FrameInput, detection: DetectionResult | None = None
    ) -> list[QualityWarning]:
        """Always returns empty list (no quality issues)."""
        return []

    @property
    def name(self) -> str:
        return "StubQualityGate"


class StrictQualityGate(QualityGate):
    """Strict quality gate with lower thresholds for production use."""

    def __init__(self):
        self._basic = BasicQualityGate(
            blur_threshold=0.005,
            low_light_threshold=0.2,
            overexposure_threshold=0.2,
            min_resolution=(200, 100),
            edge_margin_ratio=0.1,
        )

    def assess(
        self, frame: FrameInput, detection: DetectionResult | None = None
    ) -> list[QualityWarning]:
        """Apply strict quality checks."""
        return self._basic.assess(frame, detection)

    @property
    def name(self) -> str:
        return "StrictQualityGate"
