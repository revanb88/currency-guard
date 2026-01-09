"""Core module: schemas, interfaces, and unified inference pipeline."""

from currency_guard.core.interfaces import (
    AuthenticityScorer,
    DenomClassifier,
    NoteDetector,
    QualityGate,
)
from currency_guard.core.pipeline import UnifiedPipeline
from currency_guard.core.schemas import (
    AuthScoreResult,
    BoundingBox,
    CounterfeitReason,
    DenomResult,
    DetectionResult,
    FrameInput,
    QualityWarning,
    UnifiedResult,
)

__all__ = [
    # Schemas
    "FrameInput",
    "BoundingBox",
    "DetectionResult",
    "DenomResult",
    "AuthScoreResult",
    "QualityWarning",
    "CounterfeitReason",
    "UnifiedResult",
    # Interfaces
    "NoteDetector",
    "DenomClassifier",
    "AuthenticityScorer",
    "QualityGate",
    # Pipeline
    "UnifiedPipeline",
]
