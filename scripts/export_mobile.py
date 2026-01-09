#!/usr/bin/env python
"""Export PyTorch CNN models to ONNX for mobile deployment.

Usage:
    python scripts/export_mobile.py --denom-checkpoint artifacts/denom_cnn.pt
    python scripts/export_mobile.py --all --output-dir artifacts/mobile

This script:
  1. Exports PyTorch models to ONNX format
  2. Optionally simplifies the ONNX graph
  3. Generates model card metadata JSON
  4. Creates a versioned export bundle with manifest
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from currency_guard.config import load_config
from currency_guard.logging_utils import setup_logging

log = logging.getLogger(__name__)


def main() -> int:
    """Run mobile export."""
    parser = argparse.ArgumentParser(description="Export models to ONNX for mobile")
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs" / "export.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--denom-checkpoint",
        type=Path,
        default=None,
        help="Path to denomination CNN checkpoint (.pt)",
    )
    parser.add_argument(
        "--auth-checkpoint",
        type=Path,
        default=None,
        help="Path to authenticity CNN checkpoint (.pt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "artifacts" / "mobile",
        help="Output directory for exports",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1.0.0",
        help="Model version string",
    )
    parser.add_argument(
        "--opset-version",
        type=int,
        default=13,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip ONNX graph simplification",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate exported ONNX models",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging({"logging": {"level": log_level}})

    # Check if torch is available
    try:
        import torch
    except ImportError:
        log.error("PyTorch is required for CNN export. Install: pip install torch")
        return 1

    from currency_guard.ml.export_mobile import (
        export_models_to_onnx,
        validate_onnx,
    )

    # Auto-detect checkpoints if not specified
    artifacts_dir = repo_root / "artifacts"
    denom_checkpoint = args.denom_checkpoint
    auth_checkpoint = args.auth_checkpoint

    if denom_checkpoint is None:
        default_denom = artifacts_dir / "denom_cnn.pt"
        if default_denom.exists():
            denom_checkpoint = default_denom
            log.info(f"Found denomination checkpoint: {denom_checkpoint}")
        else:
            log.warning(f"No denomination checkpoint found at {default_denom}")

    if auth_checkpoint is None:
        default_auth = artifacts_dir / "auth_cnn.pt"
        if default_auth.exists():
            auth_checkpoint = default_auth
            log.info(f"Found authenticity checkpoint: {auth_checkpoint}")
        else:
            log.warning(f"No authenticity checkpoint found at {default_auth}")

    if denom_checkpoint is None and auth_checkpoint is None:
        log.error("No checkpoints found. Train CNN models first:")
        log.error("  python scripts/train_cnn.py")
        return 1

    # Export models
    log.info("=" * 60)
    log.info("EXPORTING MODELS TO ONNX")
    log.info("=" * 60)

    try:
        bundle = export_models_to_onnx(
            denom_checkpoint=denom_checkpoint,
            auth_checkpoint=auth_checkpoint,
            output_dir=args.output_dir,
            version=args.version,
            opset_version=args.opset_version,
            simplify=not args.no_simplify,
        )
    except Exception as e:
        log.error(f"Export failed: {e}")
        return 1

    # Validate if requested
    if args.validate:
        log.info("\n--- Validating ONNX Models ---")
        import numpy as np

        # Validate denomination model
        if bundle.denom_onnx_path:
            log.info(f"Validating {bundle.denom_onnx_path}")
            sample = np.random.randn(1, 3, 64, 128).astype(np.float32)
            result = validate_onnx(bundle.denom_onnx_path, sample)
            if result["valid"]:
                log.info(f"  ✓ Valid (opset {result['opset_version']})")
                if result.get("inference_test") == "passed":
                    log.info(f"  ✓ Inference test passed")
            else:
                log.error(f"  ✗ Validation failed: {result['errors']}")

        # Validate authenticity model
        if bundle.auth_onnx_path:
            log.info(f"Validating {bundle.auth_onnx_path}")
            sample = np.random.randn(1, 3, 64, 128).astype(np.float32)
            result = validate_onnx(bundle.auth_onnx_path, sample)
            if result["valid"]:
                log.info(f"  ✓ Valid (opset {result['opset_version']})")
                if result.get("inference_test") == "passed":
                    log.info(f"  ✓ Inference test passed")
            else:
                log.error(f"  ✗ Validation failed: {result['errors']}")

    # Summary
    log.info("\n" + "=" * 60)
    log.info("EXPORT COMPLETE")
    log.info("=" * 60)
    log.info(f"Output directory: {args.output_dir}")

    if bundle.denom_onnx_path:
        size_mb = bundle.denom_onnx_path.stat().st_size / (1024 * 1024)
        log.info(f"Denomination model: {bundle.denom_onnx_path.name} ({size_mb:.2f} MB)")

    if bundle.auth_onnx_path:
        size_mb = bundle.auth_onnx_path.stat().st_size / (1024 * 1024)
        log.info(f"Authenticity model: {bundle.auth_onnx_path.name} ({size_mb:.2f} MB)")

    log.info(f"Model cards: *_card.json")
    log.info(f"Manifest: manifest.json")
    log.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
