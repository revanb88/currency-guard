"""Mobile export utilities for PyTorch models.

This module provides:
  - PyTorch -> ONNX export for DenomCNN and AuthCNN
  - ONNX simplification utilities
  - Model card metadata generation
  - Export validation utilities

Conversion to TFLite/CoreML is documented separately.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model Card Metadata
# ---------------------------------------------------------------------------


@dataclass
class ModelCard:
    """Model card metadata for versioned exports.

    Includes all information needed to reproduce and deploy the model.
    """

    # Model identification
    model_name: str
    model_version: str
    model_type: str  # "denomination", "authenticity"

    # Architecture
    architecture: str  # "SimpleCNN", "MobileNet", etc.
    input_shape: tuple[int, ...]  # (C, H, W)
    output_shape: tuple[int, ...]  # (num_classes,) or (1,)
    num_parameters: int = 0

    # Training info
    training_dataset: str = "unknown"
    training_samples: int = 0
    validation_accuracy: float = 0.0
    training_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Performance metrics
    inference_latency_ms: float = 0.0  # On target device
    model_size_bytes: int = 0
    quantization: str = "none"  # "none", "fp16", "int8", "int8_dynamic"

    # Export info
    export_format: str = "onnx"  # "onnx", "tflite", "coreml"
    opset_version: int = 13
    export_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Checksums
    checkpoint_sha256: str = ""
    onnx_sha256: str = ""

    # Additional metadata
    labels: list[str] = field(default_factory=list)
    preprocessing: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, path: Path, indent: int = 2) -> None:
        """Save model card to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)
        log.info(f"Model card saved to {path}")

    @classmethod
    def from_json(cls, path: Path) -> "ModelCard":
        """Load model card from JSON file."""
        with open(path) as f:
            data = json.load(f)
        # Convert tuple fields
        if "input_shape" in data:
            data["input_shape"] = tuple(data["input_shape"])
        if "output_shape" in data:
            data["output_shape"] = tuple(data["output_shape"])
        return cls(**data)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# ---------------------------------------------------------------------------
# PyTorch -> ONNX Export
# ---------------------------------------------------------------------------


def export_denom_cnn_to_onnx(
    model_path: Path,
    output_path: Path,
    opset_version: int = 13,
    simplify: bool = True,
    dynamic_axes: bool = True,
) -> tuple[Path, ModelCard]:
    """Export DenomCNN model to ONNX format.

    Args:
        model_path: Path to PyTorch checkpoint (.pt).
        output_path: Path for output ONNX file.
        opset_version: ONNX opset version (default 13).
        simplify: Whether to simplify the ONNX graph.
        dynamic_axes: Whether to use dynamic batch size.

    Returns:
        Tuple of (onnx_path, model_card).
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError("PyTorch required: pip install torch") from e

    from currency_guard.ml.cnn_models import CNNConfig, load_denom_model

    # Load model
    model = load_denom_model(model_path, device="cpu")
    model.eval()

    # Get config from checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config: CNNConfig = checkpoint.get("config", CNNConfig())
    denominations = checkpoint.get("denominations", (10, 20, 50, 100, 200))
    metadata = checkpoint.get("metadata", {})

    # Create dummy input
    batch_size = 1
    input_shape = (batch_size, config.in_channels, config.input_size[0], config.input_size[1])
    dummy_input = torch.randn(*input_shape)

    # Configure dynamic axes
    axes = {}
    if dynamic_axes:
        axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
            "probabilities": {0: "batch_size"},
        }

    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output", "probabilities"] if hasattr(model, "denominations") else ["output"],
        dynamic_axes=axes if dynamic_axes else None,
    )

    log.info(f"Exported DenomCNN to {output_path}")

    # Simplify if requested
    if simplify:
        try:
            output_path = simplify_onnx(output_path, output_path)
        except Exception as e:
            log.warning(f"ONNX simplification failed: {e}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())

    # Create model card
    model_card = ModelCard(
        model_name="currency_guard_denom",
        model_version=metadata.get("version", "1.0.0"),
        model_type="denomination",
        architecture="SimpleCNN",
        input_shape=(config.in_channels, config.input_size[0], config.input_size[1]),
        output_shape=(len(denominations),),
        num_parameters=num_params,
        training_dataset=metadata.get("dataset", "unknown"),
        training_samples=metadata.get("num_samples", 0),
        validation_accuracy=metadata.get("val_accuracy", 0.0),
        training_date=metadata.get("training_date", ""),
        model_size_bytes=output_path.stat().st_size,
        export_format="onnx",
        opset_version=opset_version,
        checkpoint_sha256=compute_file_sha256(model_path),
        onnx_sha256=compute_file_sha256(output_path),
        labels=[str(d) for d in denominations],
        preprocessing={
            "normalize": True,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "input_range": "[0, 1]",
            "color_format": "RGB",
            "resize": list(config.input_size),
        },
    )

    return output_path, model_card


def export_auth_cnn_to_onnx(
    model_path: Path,
    output_path: Path,
    opset_version: int = 13,
    simplify: bool = True,
    dynamic_axes: bool = True,
) -> tuple[Path, ModelCard]:
    """Export AuthCNN model to ONNX format.

    Args:
        model_path: Path to PyTorch checkpoint (.pt).
        output_path: Path for output ONNX file.
        opset_version: ONNX opset version (default 13).
        simplify: Whether to simplify the ONNX graph.
        dynamic_axes: Whether to use dynamic batch size.

    Returns:
        Tuple of (onnx_path, model_card).
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError("PyTorch required: pip install torch") from e

    from currency_guard.ml.cnn_models import CNNConfig, load_auth_model

    # Load model
    model = load_auth_model(model_path, device="cpu")
    model.eval()

    # Get config from checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config: CNNConfig = checkpoint.get("config", CNNConfig())
    metadata = checkpoint.get("metadata", {})

    # Create dummy input
    batch_size = 1
    input_shape = (batch_size, config.in_channels, config.input_size[0], config.input_size[1])
    dummy_input = torch.randn(*input_shape)

    # Configure dynamic axes
    axes = {}
    if dynamic_axes:
        axes = {
            "input": {0: "batch_size"},
            "risk_score": {0: "batch_size"},
        }

    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["risk_score"],
        dynamic_axes=axes if dynamic_axes else None,
    )

    log.info(f"Exported AuthCNN to {output_path}")

    # Simplify if requested
    if simplify:
        try:
            output_path = simplify_onnx(output_path, output_path)
        except Exception as e:
            log.warning(f"ONNX simplification failed: {e}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())

    # Create model card
    model_card = ModelCard(
        model_name="currency_guard_auth",
        model_version=metadata.get("version", "1.0.0"),
        model_type="authenticity",
        architecture="SimpleCNN",
        input_shape=(config.in_channels, config.input_size[0], config.input_size[1]),
        output_shape=(1,),
        num_parameters=num_params,
        training_dataset=metadata.get("dataset", "unknown"),
        training_samples=metadata.get("num_samples", 0),
        validation_accuracy=metadata.get("val_auc", 0.0),
        training_date=metadata.get("training_date", ""),
        model_size_bytes=output_path.stat().st_size,
        export_format="onnx",
        opset_version=opset_version,
        checkpoint_sha256=compute_file_sha256(model_path),
        onnx_sha256=compute_file_sha256(output_path),
        labels=["authentic", "counterfeit"],
        preprocessing={
            "normalize": True,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "input_range": "[0, 1]",
            "color_format": "RGB",
            "resize": list(config.input_size),
        },
    )

    return output_path, model_card


# ---------------------------------------------------------------------------
# ONNX Simplification
# ---------------------------------------------------------------------------


def simplify_onnx(input_path: Path, output_path: Path | None = None) -> Path:
    """Simplify ONNX model graph.

    Uses onnx-simplifier to:
      - Constant folding
      - Remove redundant nodes
      - Fuse operations
      - Eliminate unused nodes

    Args:
        input_path: Path to input ONNX model.
        output_path: Path for simplified model (defaults to input).

    Returns:
        Path to simplified ONNX model.
    """
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        log.warning("onnx-simplifier not installed. Run: pip install onnxsim")
        return input_path

    output_path = output_path or input_path
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Load and simplify
    model = onnx.load(str(input_path))
    model_simplified, check = simplify(model)

    if not check:
        log.warning("ONNX simplification check failed, using original model")
        return input_path

    # Save simplified model
    onnx.save(model_simplified, str(output_path))
    log.info(f"Simplified ONNX model saved to {output_path}")

    return output_path


def validate_onnx(onnx_path: Path, sample_input: np.ndarray | None = None) -> dict[str, Any]:
    """Validate ONNX model.

    Args:
        onnx_path: Path to ONNX model.
        sample_input: Optional sample input for inference validation.

    Returns:
        Validation results dictionary.
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError("onnx and onnxruntime required") from e

    results: dict[str, Any] = {
        "valid": False,
        "path": str(onnx_path),
        "errors": [],
    }

    # Check model validity
    try:
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        results["valid"] = True
        results["opset_version"] = model.opset_import[0].version
        results["ir_version"] = model.ir_version
    except Exception as e:
        results["errors"].append(f"ONNX validation error: {e}")
        return results

    # Get input/output info
    results["inputs"] = []
    for inp in model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        results["inputs"].append({
            "name": inp.name,
            "shape": shape,
            "dtype": inp.type.tensor_type.elem_type,
        })

    results["outputs"] = []
    for out in model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        results["outputs"].append({
            "name": out.name,
            "shape": shape,
        })

    # Test inference
    if sample_input is not None:
        try:
            session = ort.InferenceSession(str(onnx_path))
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: sample_input})
            results["inference_test"] = "passed"
            results["output_shapes"] = [o.shape for o in outputs]
        except Exception as e:
            results["errors"].append(f"Inference error: {e}")
            results["inference_test"] = "failed"

    return results


# ---------------------------------------------------------------------------
# Export Bundle
# ---------------------------------------------------------------------------


@dataclass
class ExportBundle:
    """Complete export bundle with all artifacts."""

    denom_onnx_path: Path | None = None
    denom_model_card: ModelCard | None = None
    auth_onnx_path: Path | None = None
    auth_model_card: ModelCard | None = None
    bundle_version: str = "1.0.0"
    export_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def save_manifest(self, output_dir: Path) -> Path:
        """Save bundle manifest to JSON."""
        manifest = {
            "version": self.bundle_version,
            "timestamp": self.export_timestamp,
            "models": {},
        }

        if self.denom_onnx_path and self.denom_model_card:
            manifest["models"]["denomination"] = {
                "onnx_file": self.denom_onnx_path.name,
                "model_card": f"{self.denom_onnx_path.stem}_card.json",
                "sha256": self.denom_model_card.onnx_sha256,
            }

        if self.auth_onnx_path and self.auth_model_card:
            manifest["models"]["authenticity"] = {
                "onnx_file": self.auth_onnx_path.name,
                "model_card": f"{self.auth_onnx_path.stem}_card.json",
                "sha256": self.auth_model_card.onnx_sha256,
            }

        manifest_path = output_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        log.info(f"Bundle manifest saved to {manifest_path}")
        return manifest_path


def export_models_to_onnx(
    denom_checkpoint: Path | None = None,
    auth_checkpoint: Path | None = None,
    output_dir: Path = Path("artifacts/mobile"),
    version: str = "1.0.0",
    opset_version: int = 13,
    simplify: bool = True,
) -> ExportBundle:
    """Export all models to ONNX with model cards and manifest.

    Args:
        denom_checkpoint: Path to denomination model checkpoint.
        auth_checkpoint: Path to authenticity model checkpoint.
        output_dir: Output directory for exports.
        version: Bundle version string.
        opset_version: ONNX opset version.
        simplify: Whether to simplify ONNX graphs.

    Returns:
        ExportBundle with all export paths and model cards.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = ExportBundle(bundle_version=version)

    # Export denomination model
    if denom_checkpoint and denom_checkpoint.exists():
        denom_onnx = output_dir / f"denom_v{version}.onnx"
        onnx_path, model_card = export_denom_cnn_to_onnx(
            denom_checkpoint, denom_onnx, opset_version=opset_version, simplify=simplify
        )
        bundle.denom_onnx_path = onnx_path
        bundle.denom_model_card = model_card
        model_card.to_json(output_dir / f"denom_v{version}_card.json")

    # Export authenticity model
    if auth_checkpoint and auth_checkpoint.exists():
        auth_onnx = output_dir / f"auth_v{version}.onnx"
        onnx_path, model_card = export_auth_cnn_to_onnx(
            auth_checkpoint, auth_onnx, opset_version=opset_version, simplify=simplify
        )
        bundle.auth_onnx_path = onnx_path
        bundle.auth_model_card = model_card
        model_card.to_json(output_dir / f"auth_v{version}_card.json")

    # Save manifest
    bundle.save_manifest(output_dir)

    log.info(f"Export bundle created in {output_dir}")
    return bundle
