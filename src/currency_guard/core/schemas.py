"""Input/output dataclasses for the currency recognition pipeline.

This module defines the data contracts between pipeline stages:
  FrameInput → NoteDetector → DetectionResult
  DetectionResult → DenomClassifier → DenomResult
  DetectionResult → AuthenticityScorer → AuthScoreResult
  FrameInput → QualityGate → QualityWarning[]
  All combined → UnifiedResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class QualityIssue(str, Enum):
    """Enumeration of quality issues that may degrade accuracy."""

    BLUR = "blur"
    LOW_LIGHT = "low_light"
    OVEREXPOSED = "overexposed"
    PARTIAL_NOTE = "partial_note"
    OCCLUDED = "occluded"
    GLARE = "glare"
    MOTION_BLUR = "motion_blur"
    LOW_RESOLUTION = "low_resolution"


class CounterfeitIndicator(str, Enum):
    """Enumeration of authenticity concerns detectable via RGB camera."""

    MISSING_WATERMARK = "missing_watermark"
    BLURRED_MICROPRINT = "blurred_microprint"
    COLOR_MISMATCH = "color_mismatch"
    TEXTURE_ANOMALY = "texture_anomaly"
    THREAD_ABSENT = "thread_absent"
    INTAGLIO_FLAT = "intaglio_flat"
    SERIAL_ANOMALY = "serial_anomaly"
    DIMENSION_MISMATCH = "dimension_mismatch"


# ---------------------------------------------------------------------------
# Input dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameInput:
    """Raw camera frame input to the pipeline.

    Attributes:
        rgb: RGB image as float32 array in [0, 1], shape (H, W, 3).
        timestamp_ms: Capture timestamp in milliseconds (optional).
        source_path: Original file path if loaded from disk (optional).
        camera_id: Identifier for multi-camera setups (optional).
    """

    rgb: np.ndarray  # (H, W, 3), float32, [0..1]
    timestamp_ms: Optional[int] = None
    source_path: Optional[Path] = None
    camera_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB array, got shape {self.rgb.shape}")


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates.

    Attributes:
        x: Left edge (pixels).
        y: Top edge (pixels).
        width: Box width (pixels).
        height: Box height (pixels).
        confidence: Detection confidence in [0, 1].
    """

    x: int
    y: int
    width: int
    height: int
    confidence: float = 1.0

    @property
    def x2(self) -> int:
        """Right edge (exclusive)."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Bottom edge (exclusive)."""
        return self.y + self.height

    @property
    def area(self) -> int:
        """Bounding box area in pixels."""
        return self.width * self.height


# ---------------------------------------------------------------------------
# Stage output dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionResult:
    """Output of the NoteDetector stage.

    Attributes:
        detected: Whether a currency note was detected.
        bbox: Bounding box of the detected note (None if not detected).
        cropped_rgb: Cropped and aligned note image, shape (H, W, 3), float32 [0, 1].
        orientation_degrees: Rotation applied to align the note (0, 90, 180, 270).
        detection_confidence: Confidence that detection is correct.
    """

    detected: bool
    bbox: Optional[BoundingBox] = None
    cropped_rgb: Optional[np.ndarray] = None
    orientation_degrees: int = 0
    detection_confidence: float = 0.0


@dataclass(frozen=True)
class DenomResult:
    """Output of the DenomClassifier stage.

    Attributes:
        denomination: Predicted denomination value (e.g., 10, 20, 50, 100, 200).
        currency_code: ISO 4217 currency code (e.g., "INR", "USD").
        confidence: Classification confidence in [0, 1].
        top_k: Top-K predictions as list of (denomination, confidence) tuples.
    """

    denomination: int
    currency_code: str = "INR"
    confidence: float = 0.0
    top_k: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True)
class CounterfeitReason:
    """Explanation for an authenticity concern.

    Attributes:
        indicator: Type of concern detected.
        severity: Severity score in [0, 1] (1 = high concern).
        description: Human-readable explanation.
        region_bbox: Bounding box of the affected region (optional).
    """

    indicator: CounterfeitIndicator
    severity: float
    description: str
    region_bbox: Optional[BoundingBox] = None


@dataclass(frozen=True)
class AuthScoreResult:
    """Output of the AuthenticityScorer stage.

    Attributes:
        risk_score: Overall counterfeit risk in [0, 1] (0 = authentic, 1 = likely fake).
        is_authentic: Soft recommendation (risk_score < threshold).
        confidence: Confidence in the risk score.
        reasons: List of specific concerns contributing to the risk score.
    """

    risk_score: float
    is_authentic: bool
    confidence: float = 0.0
    reasons: tuple[CounterfeitReason, ...] = ()


@dataclass(frozen=True)
class QualityWarning:
    """Quality issue detected in the input frame.

    Attributes:
        issue: Type of quality issue.
        severity: Severity in [0, 1] (1 = severe).
        message: Human-readable warning message.
    """

    issue: QualityIssue
    severity: float
    message: str


# ---------------------------------------------------------------------------
# Unified output
# ---------------------------------------------------------------------------


@dataclass
class UnifiedResult:
    """Unified output of the full inference pipeline.

    This is the top-level result returned to callers, combining all stages.

    Attributes:
        denomination: Predicted denomination (0 if not detected).
        confidence: Denomination classification confidence.
        authenticity_risk_score: Counterfeit risk in [0, 1].
        reasons: Explanations for authenticity concerns.
        quality_warnings: Quality issues that may affect accuracy.
        detection: Full detection result (optional).
        denom_result: Full denomination result (optional).
        auth_result: Full authenticity result (optional).
        success: Whether the pipeline completed successfully.
        error_message: Error message if success is False.
    """

    denomination: int = 0
    confidence: float = 0.0
    authenticity_risk_score: float = 0.0
    reasons: list[CounterfeitReason] = field(default_factory=list)
    quality_warnings: list[QualityWarning] = field(default_factory=list)
    detection: Optional[DetectionResult] = None
    denom_result: Optional[DenomResult] = None
    auth_result: Optional[AuthScoreResult] = None
    success: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize to JSON-friendly dictionary."""
        return {
            "denomination": self.denomination,
            "confidence": round(self.confidence, 4),
            "authenticity_risk_score": round(self.authenticity_risk_score, 4),
            "reasons": [
                {
                    "indicator": r.indicator.value,
                    "severity": round(r.severity, 3),
                    "description": r.description,
                }
                for r in self.reasons
            ],
            "quality_warnings": [
                {
                    "issue": w.issue.value,
                    "severity": round(w.severity, 3),
                    "message": w.message,
                }
                for w in self.quality_warnings
            ],
            "success": self.success,
            "error_message": self.error_message,
        }
