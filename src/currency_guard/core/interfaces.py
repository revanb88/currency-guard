"""Abstract interfaces for the currency recognition pipeline.

Each interface defines a single responsibility in the pipeline:
  - NoteDetector: Locate and extract currency note ROI from raw frame.
  - DenomClassifier: Classify the denomination of a detected note.
  - AuthenticityScorer: Score the counterfeit risk of a detected note.
  - QualityGate: Assess input quality and flag issues.

Implementations can be swapped (e.g., stub → CNN → transformer) without
changing the pipeline orchestration logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from currency_guard.core.schemas import (
    AuthScoreResult,
    DenomResult,
    DetectionResult,
    FrameInput,
    QualityWarning,
)


class NoteDetector(ABC):
    """Abstract interface for currency note detection and ROI extraction.

    Responsibilities:
      - Detect presence of a currency note in the frame.
      - Localize the note with a bounding box.
      - Extract and align the note region (de-skew, canonical orientation).
      - Handle partial notes and multiple notes (return primary).

    Input: FrameInput (raw RGB frame)
    Output: DetectionResult (detected, bbox, cropped_rgb, orientation)
    """

    @abstractmethod
    def detect(self, frame: FrameInput) -> DetectionResult:
        """Detect and extract currency note from the input frame.

        Args:
            frame: Raw camera frame input.

        Returns:
            DetectionResult with detection status, bounding box, and cropped image.
        """
        ...

    def warm_up(self) -> None:
        """Optional warm-up for model loading or JIT compilation."""
        pass

    @property
    def name(self) -> str:
        """Human-readable name for logging/debugging."""
        return self.__class__.__name__


class DenomClassifier(ABC):
    """Abstract interface for denomination classification.

    Responsibilities:
      - Classify the denomination (e.g., 10, 20, 50, 100, 200 INR).
      - Optionally identify currency code and series/version.
      - Provide confidence scores and top-K alternatives.

    Input: DetectionResult (cropped, aligned note image)
    Output: DenomResult (denomination, currency_code, confidence, top_k)
    """

    @abstractmethod
    def classify(self, detection: DetectionResult) -> DenomResult:
        """Classify the denomination of a detected note.

        Args:
            detection: Detection result containing cropped note image.

        Returns:
            DenomResult with predicted denomination and confidence.

        Raises:
            ValueError: If detection.detected is False or cropped_rgb is None.
        """
        ...

    @property
    def supported_denominations(self) -> tuple[int, ...]:
        """List of denominations this classifier can recognize."""
        return (10, 20, 50, 100, 200)

    @property
    def currency_code(self) -> str:
        """ISO 4217 currency code (e.g., 'INR')."""
        return "INR"

    @property
    def name(self) -> str:
        """Human-readable name for logging/debugging."""
        return self.__class__.__name__


class AuthenticityScorer(ABC):
    """Abstract interface for counterfeit risk scoring.

    Responsibilities:
      - Analyze security features visible in RGB (texture, watermark hints, etc.).
      - Produce a calibrated risk score in [0, 1].
      - Provide explainable reasons for elevated risk.
      - Acknowledge limitations of camera-only detection.

    Input: DetectionResult (cropped, aligned note image)
    Output: AuthScoreResult (risk_score, is_authentic, reasons)

    NOTE: This is a RISK SCORE, not a definitive authenticity claim.
          RGB camera inspection cannot detect all counterfeit types.
    """

    @abstractmethod
    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Score the counterfeit risk of a detected note.

        Args:
            detection: Detection result containing cropped note image.

        Returns:
            AuthScoreResult with risk score, recommendation, and reasons.

        Raises:
            ValueError: If detection.detected is False or cropped_rgb is None.
        """
        ...

    @property
    def risk_threshold(self) -> float:
        """Threshold above which is_authentic returns False."""
        return 0.5

    @property
    def name(self) -> str:
        """Human-readable name for logging/debugging."""
        return self.__class__.__name__


class QualityGate(ABC):
    """Abstract interface for input quality assessment.

    Responsibilities:
      - Detect blur, low light, overexposure, glare.
      - Flag partial/occluded notes.
      - Provide actionable warnings to guide user (e.g., "Move to better light").

    Input: FrameInput (raw RGB frame) and optionally DetectionResult
    Output: list[QualityWarning]

    The pipeline uses quality warnings to:
      - Skip inference if quality is too poor.
      - Adjust confidence scores.
      - Provide user feedback.
    """

    @abstractmethod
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
        ...

    @property
    def min_acceptable_score(self) -> float:
        """Minimum quality score to proceed with inference (0-1)."""
        return 0.3

    @property
    def name(self) -> str:
        """Human-readable name for logging/debugging."""
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Type aliases for dependency injection
# ---------------------------------------------------------------------------

PipelineComponents = dict[str, Any]
"""Type alias for pipeline component registry."""
