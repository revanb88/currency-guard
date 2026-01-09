"""Unit tests for demo application utilities.

Tests:
  - Console UI formatting
  - Inference result dataclasses
  - Batch results and JSON output
  - Image annotation (when PIL available)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestConsoleUI:
    """Tests for console UI."""

    def test_console_ui_creation(self):
        """Test ConsoleUI creation."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        assert not ui.use_color

    def test_console_ui_color_detection(self):
        """Test color support detection."""
        from currency_guard.demo.console_ui import supports_color

        # Should return bool
        result = supports_color()
        assert isinstance(result, bool)

    def test_print_prediction_no_color(self, capsys):
        """Test prediction printing without color."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.print_prediction(
            filename="test.png",
            denomination=100,
            confidence=0.95,
            risk_score=0.02,
        )

        captured = capsys.readouterr()
        assert "test.png" in captured.out
        assert "100" in captured.out
        assert "AUTHENTIC" in captured.out

    def test_print_prediction_suspicious(self, capsys):
        """Test prediction printing for suspicious result."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.print_prediction(
            filename="suspicious.png",
            denomination=50,
            confidence=0.7,
            risk_score=0.5,
        )

        captured = capsys.readouterr()
        assert "SUSPICIOUS" in captured.out

    def test_print_prediction_counterfeit(self, capsys):
        """Test prediction printing for counterfeit result."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.print_prediction(
            filename="fake.png",
            denomination=200,
            confidence=0.8,
            risk_score=0.9,
        )

        captured = capsys.readouterr()
        assert "COUNTERFEIT" in captured.out

    def test_print_prediction_with_warnings(self, capsys):
        """Test prediction printing with warnings."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.print_prediction(
            filename="blurry.png",
            denomination=100,
            confidence=0.6,
            risk_score=0.1,
            warnings=[
                {"issue": "blur", "severity": 0.7, "message": "Image is blurry"},
            ],
        )

        captured = capsys.readouterr()
        assert "blur" in captured.out
        assert "Quality Warnings" in captured.out

    def test_print_summary(self, capsys):
        """Test summary printing."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.print_summary(
            total=100,
            authentic=80,
            suspicious=15,
            counterfeit=5,
            processing_time=10.5,
        )

        captured = capsys.readouterr()
        assert "SUMMARY" in captured.out
        assert "100" in captured.out
        assert "80" in captured.out

    def test_header_and_subheader(self, capsys):
        """Test header and subheader printing."""
        from currency_guard.demo.console_ui import ConsoleUI

        ui = ConsoleUI(use_color=False)
        ui.header("Test Header")
        ui.subheader("Test Subheader")

        captured = capsys.readouterr()
        assert "Test Header" in captured.out
        assert "Test Subheader" in captured.out


class TestInferenceResult:
    """Tests for inference result dataclass."""

    def test_inference_result_creation(self):
        """Test InferenceResult creation."""
        from currency_guard.demo.inference import InferenceResult

        result = InferenceResult(
            filename="test.png",
            denomination=100,
            confidence=0.95,
            risk_score=0.02,
        )

        assert result.filename == "test.png"
        assert result.denomination == 100
        assert result.confidence == 0.95
        assert result.risk_score == 0.02
        assert result.is_authentic  # Default

    def test_inference_result_to_dict(self):
        """Test InferenceResult to dictionary conversion."""
        from currency_guard.demo.inference import InferenceResult

        result = InferenceResult(
            filename="test.png",
            denomination=50,
            confidence=0.8,
            risk_score=0.1,
            processing_time_ms=15.5,
        )

        d = result.to_dict()
        assert d["filename"] == "test.png"
        assert d["denomination"] == 50
        assert d["confidence"] == 0.8
        assert d["processing_time_ms"] == 15.5


class TestBatchResults:
    """Tests for batch results."""

    def test_batch_results_creation(self):
        """Test BatchResults creation."""
        from currency_guard.demo.inference import BatchResults, InferenceResult

        results = [
            InferenceResult(filename="1.png", denomination=100, confidence=0.9, risk_score=0.1),
            InferenceResult(filename="2.png", denomination=50, confidence=0.8, risk_score=0.5),
            InferenceResult(filename="3.png", denomination=200, confidence=0.7, risk_score=0.9),
        ]

        batch = BatchResults(results=results, total_time_seconds=3.0)

        assert len(batch.results) == 3
        assert batch.total_time_seconds == 3.0

    def test_batch_results_to_dict(self):
        """Test BatchResults to dictionary conversion."""
        from currency_guard.demo.inference import BatchResults, InferenceResult

        results = [
            InferenceResult(filename="1.png", denomination=100, confidence=0.9, risk_score=0.1),
            InferenceResult(filename="2.png", denomination=50, confidence=0.8, risk_score=0.5),
        ]

        batch = BatchResults(results=results, total_time_seconds=2.0, images_per_second=1.0)

        d = batch.to_dict()
        assert d["total_images"] == 2
        assert "summary" in d
        assert "results" in d
        assert len(d["results"]) == 2

    def test_batch_results_summary(self):
        """Test BatchResults summary statistics."""
        from currency_guard.demo.inference import BatchResults, InferenceResult

        results = [
            InferenceResult(filename="1.png", denomination=100, confidence=0.9, risk_score=0.1),  # Authentic
            InferenceResult(filename="2.png", denomination=50, confidence=0.8, risk_score=0.5),   # Suspicious
            InferenceResult(filename="3.png", denomination=200, confidence=0.7, risk_score=0.8),  # Counterfeit
        ]

        batch = BatchResults(results=results)
        d = batch.to_dict()

        assert d["summary"]["authentic"] == 1
        assert d["summary"]["suspicious"] == 1
        assert d["summary"]["counterfeit"] == 1

    def test_batch_results_to_json(self):
        """Test BatchResults JSON serialization."""
        from currency_guard.demo.inference import BatchResults, InferenceResult

        results = [
            InferenceResult(filename="test.png", denomination=100, confidence=0.9, risk_score=0.1),
        ]

        batch = BatchResults(results=results)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)

        batch.to_json(path)

        # Verify JSON is valid
        with open(path) as f:
            data = json.load(f)

        assert data["total_images"] == 1
        assert "model_version" in data
        assert "timestamp" in data

        path.unlink()


class TestImageAnnotator:
    """Tests for image annotation."""

    @pytest.fixture
    def pil_available(self):
        """Check if PIL is available."""
        try:
            from PIL import Image  # noqa: F401
            return True
        except ImportError:
            return False

    def test_annotator_creation(self, pil_available):
        """Test ImageAnnotator creation."""
        if not pil_available:
            pytest.skip("PIL not available")

        from currency_guard.demo.annotate import ImageAnnotator

        annotator = ImageAnnotator()
        assert annotator is not None

    def test_annotator_config(self, pil_available):
        """Test AnnotationConfig."""
        if not pil_available:
            pytest.skip("PIL not available")

        from currency_guard.demo.annotate import AnnotationConfig

        config = AnnotationConfig(
            font_size=20,
            line_width=5,
            authentic_color=(0, 255, 0),
        )

        assert config.font_size == 20
        assert config.line_width == 5
        assert config.authentic_color == (0, 255, 0)

    def test_annotate_image(self, pil_available):
        """Test image annotation."""
        if not pil_available:
            pytest.skip("PIL not available")

        from currency_guard.demo.annotate import ImageAnnotator
        import numpy as np

        # Create dummy image
        image = np.random.rand(100, 200, 3).astype(np.float32)

        annotator = ImageAnnotator()
        result = annotator.annotate(
            image=image,
            denomination=100,
            confidence=0.95,
            risk_score=0.02,
        )

        # Result should be PIL Image
        from PIL import Image
        assert isinstance(result, Image.Image)

    def test_annotate_image_with_bbox(self, pil_available):
        """Test image annotation with bounding box."""
        if not pil_available:
            pytest.skip("PIL not available")

        from currency_guard.demo.annotate import ImageAnnotator
        import numpy as np

        image = np.random.rand(100, 200, 3).astype(np.float32)

        annotator = ImageAnnotator()
        result = annotator.annotate(
            image=image,
            denomination=50,
            confidence=0.8,
            risk_score=0.5,
            bbox=(10, 20, 150, 80),
        )

        from PIL import Image
        assert isinstance(result, Image.Image)

    def test_annotate_convenience_function(self, pil_available):
        """Test annotate_image convenience function."""
        if not pil_available:
            pytest.skip("PIL not available")

        from currency_guard.demo.annotate import annotate_image
        import numpy as np

        image = np.random.rand(100, 200, 3).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = Path(f.name)

        result = annotate_image(
            image=image,
            denomination=100,
            confidence=0.9,
            risk_score=0.1,
            output_path=path,
        )

        assert path.exists()
        assert path.stat().st_size > 0

        path.unlink()


class TestFolderInference:
    """Tests for folder inference."""

    def test_batch_results_empty(self):
        """Test empty batch results."""
        from currency_guard.demo.inference import BatchResults

        batch = BatchResults(results=[])
        d = batch.to_dict()

        assert d["total_images"] == 0
        assert d["summary"] == {}


class TestPrintPrediction:
    """Tests for print_prediction convenience function."""

    def test_print_prediction_function(self, capsys):
        """Test print_prediction convenience function."""
        from currency_guard.demo.console_ui import print_prediction

        result = {
            "filename": "test.png",
            "denomination": 100,
            "confidence": 0.95,
            "risk_score": 0.02,
        }

        print_prediction(result, use_color=False)

        captured = capsys.readouterr()
        assert "test.png" in captured.out


class TestModuleImports:
    """Tests for module imports."""

    def test_demo_module_imports(self):
        """Test that demo module imports work."""
        from currency_guard.demo import (
            ConsoleUI,
            InferenceResult,
            print_prediction,
        )

        assert ConsoleUI is not None
        assert InferenceResult is not None
        assert print_prediction is not None

    def test_console_ui_colors(self):
        """Test Colors class."""
        from currency_guard.demo.console_ui import Colors

        assert Colors.RED is not None
        assert Colors.GREEN is not None
        assert Colors.RESET is not None
