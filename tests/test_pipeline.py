"""Tests for the unified inference pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from currency_guard.core import (
    AuthScoreResult,
    DenomResult,
    DetectionResult,
    FrameInput,
    UnifiedPipeline,
    UnifiedResult,
)
from currency_guard.cv import StubNoteDetector, StubQualityGate
from currency_guard.ml import StubAuthenticityScorer, StubDenomClassifier


class TestUnifiedPipeline:
    """Tests for UnifiedPipeline."""

    def test_pipeline_with_stubs(self) -> None:
        """Pipeline runs end-to-end with stub components."""
        pipeline = UnifiedPipeline(
            detector=StubNoteDetector(),
            classifier=StubDenomClassifier(seed=42),
            scorer=StubAuthenticityScorer(fixed_risk=0.05),
            quality_gate=StubQualityGate(),
        )

        # Create synthetic frame
        rgb = np.random.rand(64, 128, 3).astype(np.float32)
        frame = FrameInput(rgb=rgb)

        result = pipeline.process(frame)

        assert result.success is True
        assert result.denomination in (10, 20, 50, 100, 200)
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.authenticity_risk_score <= 1.0
        assert isinstance(result.reasons, list)
        assert isinstance(result.quality_warnings, list)

    def test_pipeline_to_dict(self) -> None:
        """UnifiedResult.to_dict() produces valid JSON-serializable output."""
        pipeline = UnifiedPipeline(
            detector=StubNoteDetector(),
            classifier=StubDenomClassifier(seed=123),
            scorer=StubAuthenticityScorer(fixed_risk=0.1),
            quality_gate=StubQualityGate(),
        )

        rgb = np.random.rand(64, 128, 3).astype(np.float32)
        result = pipeline.process(FrameInput(rgb=rgb))

        d = result.to_dict()
        assert "denomination" in d
        assert "confidence" in d
        assert "authenticity_risk_score" in d
        assert "reasons" in d
        assert "quality_warnings" in d
        assert "success" in d

    def test_frame_input_validation(self) -> None:
        """FrameInput validates RGB array shape."""
        # Valid
        FrameInput(rgb=np.zeros((64, 128, 3), dtype=np.float32))

        # Invalid: wrong number of channels
        with pytest.raises(ValueError, match="Expected"):
            FrameInput(rgb=np.zeros((64, 128, 4), dtype=np.float32))

        # Invalid: 2D array
        with pytest.raises(ValueError, match="Expected"):
            FrameInput(rgb=np.zeros((64, 128), dtype=np.float32))

    def test_pipeline_components_property(self) -> None:
        """Pipeline exposes component names."""
        pipeline = UnifiedPipeline(
            detector=StubNoteDetector(),
            classifier=StubDenomClassifier(),
            scorer=StubAuthenticityScorer(),
            quality_gate=StubQualityGate(),
        )

        components = pipeline.components
        assert components["detector"] == "StubNoteDetector"
        assert components["classifier"] == "StubDenomClassifier"
        assert "StubAuthenticityScorer" in components["scorer"]
        assert components["quality_gate"] == "StubQualityGate"
