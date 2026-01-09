"""Unified inference pipeline orchestrating all recognition stages.

The UnifiedPipeline combines:
  - QualityGate: Pre-flight quality checks
  - NoteDetector: ROI extraction and alignment
  - DenomClassifier: Denomination classification
  - AuthenticityScorer: Counterfeit risk scoring

Returns a UnifiedResult with:
  {denomination, confidence, authenticity_risk_score, reasons[], quality_warnings[]}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from currency_guard.core.interfaces import (
    AuthenticityScorer,
    DenomClassifier,
    NoteDetector,
    QualityGate,
)
from currency_guard.core.schemas import (
    DetectionResult,
    FrameInput,
    UnifiedResult,
)

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the unified pipeline.

    Attributes:
        skip_on_poor_quality: If True, skip inference when quality is too poor.
        quality_severity_threshold: Max severity before skipping (0-1).
        min_detection_confidence: Minimum detection confidence to proceed.
        risk_threshold: Threshold for is_authentic recommendation.
        log_timings: If True, log timing for each stage.
    """

    skip_on_poor_quality: bool = True
    quality_severity_threshold: float = 0.8
    min_detection_confidence: float = 0.3
    risk_threshold: float = 0.5
    log_timings: bool = False


class UnifiedPipeline:
    """Unified inference pipeline for currency recognition.

    Orchestrates the full flow:
        Frame → QualityGate → NoteDetector → DenomClassifier + AuthenticityScorer → UnifiedResult

    Example:
        >>> pipeline = UnifiedPipeline(detector, classifier, scorer, quality_gate)
        >>> result = pipeline.process(frame_input)
        >>> print(result.to_dict())
        {'denomination': 100, 'confidence': 0.95, 'authenticity_risk_score': 0.02, ...}
    """

    def __init__(
        self,
        detector: NoteDetector,
        classifier: DenomClassifier,
        scorer: AuthenticityScorer,
        quality_gate: QualityGate,
        config: Optional[PipelineConfig] = None,
    ):
        """Initialize the unified pipeline.

        Args:
            detector: NoteDetector implementation.
            classifier: DenomClassifier implementation.
            scorer: AuthenticityScorer implementation.
            quality_gate: QualityGate implementation.
            config: Pipeline configuration (uses defaults if None).
        """
        self._detector = detector
        self._classifier = classifier
        self._scorer = scorer
        self._quality_gate = quality_gate
        self._config = config or PipelineConfig()

    def process(self, frame: FrameInput) -> UnifiedResult:
        """Run the full inference pipeline on a frame.

        Args:
            frame: Raw camera frame input.

        Returns:
            UnifiedResult with denomination, confidence, risk score, reasons, warnings.
        """
        result = UnifiedResult()

        try:
            # Stage 1: Quality assessment
            quality_warnings = self._quality_gate.assess(frame, detection=None)
            result.quality_warnings = list(quality_warnings)

            # Check if quality is too poor to proceed
            if self._config.skip_on_poor_quality and quality_warnings:
                max_severity = max(w.severity for w in quality_warnings)
                if max_severity >= self._config.quality_severity_threshold:
                    log.warning("Quality too poor (severity=%.2f), skipping inference", max_severity)
                    result.success = False
                    result.error_message = f"Image quality too poor: {quality_warnings[0].message}"
                    return result

            # Stage 2: Note detection
            detection = self._detector.detect(frame)
            result.detection = detection

            if not detection.detected:
                log.info("No currency note detected in frame")
                result.success = True
                result.error_message = "No currency note detected"
                return result

            if detection.detection_confidence < self._config.min_detection_confidence:
                log.info(
                    "Detection confidence too low: %.2f < %.2f",
                    detection.detection_confidence,
                    self._config.min_detection_confidence,
                )
                result.success = True
                result.error_message = "Detection confidence too low"
                return result

            # Update quality warnings with detection info
            post_detection_warnings = self._quality_gate.assess(frame, detection=detection)
            for w in post_detection_warnings:
                if w not in result.quality_warnings:
                    result.quality_warnings.append(w)

            # Stage 3: Denomination classification
            denom_result = self._classifier.classify(detection)
            result.denom_result = denom_result
            result.denomination = denom_result.denomination
            result.confidence = denom_result.confidence

            # Stage 4: Authenticity scoring
            auth_result = self._scorer.score(detection)
            result.auth_result = auth_result
            result.authenticity_risk_score = auth_result.risk_score
            result.reasons = list(auth_result.reasons)

            log.info(
                "Pipeline complete: denom=%d (conf=%.2f), risk=%.3f, warnings=%d, reasons=%d",
                result.denomination,
                result.confidence,
                result.authenticity_risk_score,
                len(result.quality_warnings),
                len(result.reasons),
            )

        except Exception as e:
            log.exception("Pipeline error: %s", e)
            result.success = False
            result.error_message = str(e)

        return result

    def process_image_path(self, path: Path) -> UnifiedResult:
        """Convenience method to process an image file.

        Args:
            path: Path to image file (JPEG, PNG, etc.).

        Returns:
            UnifiedResult from processing the image.
        """
        img = Image.open(path).convert("RGB")
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        frame = FrameInput(rgb=rgb, source_path=path)
        return self.process(frame)

    def process_rgb_array(self, rgb: np.ndarray) -> UnifiedResult:
        """Convenience method to process a raw RGB array.

        Args:
            rgb: RGB array, either uint8 [0, 255] or float32 [0, 1].

        Returns:
            UnifiedResult from processing the array.
        """
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255.0
        frame = FrameInput(rgb=rgb)
        return self.process(frame)

    def warm_up(self) -> None:
        """Warm up all pipeline components (useful for JIT models)."""
        self._detector.warm_up()
        log.info("Pipeline warmed up")

    @property
    def components(self) -> dict[str, str]:
        """Names of all pipeline components."""
        return {
            "detector": self._detector.name,
            "classifier": self._classifier.name,
            "scorer": self._scorer.name,
            "quality_gate": self._quality_gate.name,
        }
