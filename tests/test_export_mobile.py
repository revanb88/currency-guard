"""Unit tests for mobile export utilities.

Tests:
  - Model card creation and serialization
  - SHA256 computation
  - Export bundle manifest
  - ONNX validation (when dependencies available)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestModelCard:
    """Tests for ModelCard dataclass."""

    def test_model_card_creation(self):
        """Test basic model card creation."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test_model",
            model_version="1.0.0",
            model_type="denomination",
            architecture="SimpleCNN",
            input_shape=(3, 64, 128),
            output_shape=(5,),
            num_parameters=12345,
        )

        assert card.model_name == "test_model"
        assert card.model_version == "1.0.0"
        assert card.input_shape == (3, 64, 128)
        assert card.num_parameters == 12345

    def test_model_card_to_dict(self):
        """Test model card to dictionary conversion."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test_model",
            model_version="1.0.0",
            model_type="authenticity",
            architecture="SimpleCNN",
            input_shape=(3, 64, 128),
            output_shape=(1,),
            labels=["authentic", "counterfeit"],
        )

        d = card.to_dict()
        assert d["model_name"] == "test_model"
        assert d["labels"] == ["authentic", "counterfeit"]
        assert isinstance(d["input_shape"], tuple)

    def test_model_card_json_round_trip(self):
        """Test model card JSON serialization and loading."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test_model",
            model_version="2.0.0",
            model_type="denomination",
            architecture="MobileNet",
            input_shape=(3, 224, 224),
            output_shape=(10,),
            num_parameters=500000,
            labels=["10", "20", "50", "100", "200"],
            preprocessing={"normalize": True, "mean": [0.5, 0.5, 0.5]},
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)

        card.to_json(path)

        # Load and verify
        loaded = ModelCard.from_json(path)
        assert loaded.model_name == "test_model"
        assert loaded.model_version == "2.0.0"
        assert loaded.input_shape == (3, 224, 224)
        assert loaded.labels == ["10", "20", "50", "100", "200"]

        path.unlink()

    def test_model_card_defaults(self):
        """Test model card default values."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test",
            model_version="1.0.0",
            model_type="test",
            architecture="test",
            input_shape=(3,),
            output_shape=(1,),
        )

        assert card.num_parameters == 0
        assert card.training_samples == 0
        assert card.quantization == "none"
        assert card.export_format == "onnx"
        assert card.opset_version == 13
        assert len(card.labels) == 0


class TestFileSha256:
    """Tests for SHA256 computation."""

    def test_sha256_computation(self):
        """Test SHA256 hash computation."""
        from currency_guard.ml.export_mobile import compute_file_sha256

        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = Path(f.name)
            f.write(b"test content for hashing")

        sha = compute_file_sha256(path)

        # SHA256 should be 64 hex characters
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)

        # Same content should produce same hash
        sha2 = compute_file_sha256(path)
        assert sha == sha2

        path.unlink()

    def test_sha256_different_content(self):
        """Test SHA256 produces different hashes for different content."""
        from currency_guard.ml.export_mobile import compute_file_sha256

        with tempfile.NamedTemporaryFile(delete=False) as f1:
            path1 = Path(f1.name)
            f1.write(b"content 1")

        with tempfile.NamedTemporaryFile(delete=False) as f2:
            path2 = Path(f2.name)
            f2.write(b"content 2")

        sha1 = compute_file_sha256(path1)
        sha2 = compute_file_sha256(path2)

        assert sha1 != sha2

        path1.unlink()
        path2.unlink()


class TestExportBundle:
    """Tests for ExportBundle."""

    def test_bundle_creation(self):
        """Test export bundle creation."""
        from currency_guard.ml.export_mobile import ExportBundle

        bundle = ExportBundle(bundle_version="1.0.0")

        assert bundle.bundle_version == "1.0.0"
        assert bundle.denom_onnx_path is None
        assert bundle.auth_onnx_path is None

    def test_bundle_manifest_empty(self):
        """Test bundle manifest with no models."""
        from currency_guard.ml.export_mobile import ExportBundle

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            bundle = ExportBundle(bundle_version="1.0.0")

            manifest_path = bundle.save_manifest(output_dir)

            assert manifest_path.exists()

            with open(manifest_path) as f:
                manifest = json.load(f)

            assert manifest["version"] == "1.0.0"
            assert "timestamp" in manifest
            assert manifest["models"] == {}

    def test_bundle_manifest_with_models(self):
        """Test bundle manifest with model cards."""
        from currency_guard.ml.export_mobile import ExportBundle, ModelCard

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            # Create dummy ONNX file
            denom_onnx = output_dir / "denom_v1.0.0.onnx"
            denom_onnx.write_bytes(b"dummy onnx content")

            # Create model card
            denom_card = ModelCard(
                model_name="denom",
                model_version="1.0.0",
                model_type="denomination",
                architecture="SimpleCNN",
                input_shape=(3, 64, 128),
                output_shape=(5,),
                onnx_sha256="abc123",
            )

            bundle = ExportBundle(
                bundle_version="1.0.0",
                denom_onnx_path=denom_onnx,
                denom_model_card=denom_card,
            )

            manifest_path = bundle.save_manifest(output_dir)

            with open(manifest_path) as f:
                manifest = json.load(f)

            assert "denomination" in manifest["models"]
            assert manifest["models"]["denomination"]["onnx_file"] == "denom_v1.0.0.onnx"
            assert manifest["models"]["denomination"]["sha256"] == "abc123"


class TestOnnxValidation:
    """Tests for ONNX validation (requires onnx and onnxruntime)."""

    @pytest.fixture
    def onnx_available(self):
        """Check if ONNX dependencies are available."""
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def test_validate_onnx_missing_deps(self, onnx_available):
        """Test validation when dependencies are missing."""
        if onnx_available:
            pytest.skip("ONNX available, skipping missing deps test")

        from currency_guard.ml.export_mobile import validate_onnx

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path = Path(f.name)
            f.write(b"not a real onnx")

        with pytest.raises(ImportError):
            validate_onnx(path)

        path.unlink()


class TestExportFunctions:
    """Tests for export functions (requires torch)."""

    @pytest.fixture
    def torch_available(self):
        """Check if PyTorch is available."""
        try:
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def test_export_without_torch(self, torch_available):
        """Test export function raises error without torch."""
        if torch_available:
            pytest.skip("Torch available, skipping missing deps test")

        from currency_guard.ml.export_mobile import export_denom_cnn_to_onnx

        with pytest.raises(ImportError):
            export_denom_cnn_to_onnx(Path("dummy.pt"), Path("output.onnx"))


class TestModelCardPreprocessing:
    """Tests for model card preprocessing metadata."""

    def test_preprocessing_metadata(self):
        """Test preprocessing metadata in model card."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test",
            model_version="1.0.0",
            model_type="denomination",
            architecture="CNN",
            input_shape=(3, 64, 128),
            output_shape=(5,),
            preprocessing={
                "normalize": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "input_range": "[0, 1]",
                "color_format": "RGB",
                "resize": [64, 128],
            },
        )

        d = card.to_dict()
        assert d["preprocessing"]["normalize"] is True
        assert d["preprocessing"]["mean"] == [0.485, 0.456, 0.406]
        assert d["preprocessing"]["color_format"] == "RGB"

    def test_preprocessing_json_round_trip(self):
        """Test preprocessing survives JSON round trip."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test",
            model_version="1.0.0",
            model_type="denomination",
            architecture="CNN",
            input_shape=(3, 64, 128),
            output_shape=(5,),
            preprocessing={
                "normalize": True,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            },
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)

        card.to_json(path)
        loaded = ModelCard.from_json(path)

        assert loaded.preprocessing["normalize"] is True
        assert loaded.preprocessing["mean"] == [0.5, 0.5, 0.5]

        path.unlink()


class TestVersioning:
    """Tests for model versioning."""

    def test_version_in_export_bundle(self):
        """Test version string in export bundle."""
        from currency_guard.ml.export_mobile import ExportBundle

        bundle = ExportBundle(bundle_version="2.1.3")
        assert bundle.bundle_version == "2.1.3"

    def test_timestamp_generation(self):
        """Test timestamp is auto-generated."""
        from currency_guard.ml.export_mobile import ModelCard

        card = ModelCard(
            model_name="test",
            model_version="1.0.0",
            model_type="test",
            architecture="test",
            input_shape=(3,),
            output_shape=(1,),
        )

        # Timestamp should be ISO format with timezone
        assert "T" in card.export_timestamp
        assert "+" in card.export_timestamp or "Z" in card.export_timestamp
