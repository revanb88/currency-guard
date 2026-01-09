#!/usr/bin/env python
"""Convert ONNX models to TensorFlow Lite format.

Usage:
    python scripts/convert_tflite.py --onnx artifacts/mobile/denom_v1.0.0.onnx
    python scripts/convert_tflite.py --all --input-dir artifacts/mobile

Requirements:
    pip install onnx-tf tensorflow

This is a placeholder/guide script. Full conversion requires:
  1. onnx-tf (ONNX to TensorFlow SavedModel)
  2. tensorflow (TFLite converter)

See docs/mobile_export.md for detailed instructions.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def check_dependencies() -> tuple[bool, list[str]]:
    """Check if conversion dependencies are available."""
    missing = []

    try:
        import onnx  # noqa: F401
    except ImportError:
        missing.append("onnx")

    try:
        import onnx_tf  # noqa: F401
    except ImportError:
        missing.append("onnx-tf")

    try:
        import tensorflow as tf  # noqa: F401
    except ImportError:
        missing.append("tensorflow")

    return len(missing) == 0, missing


def convert_onnx_to_tflite(
    onnx_path: Path,
    output_path: Path | None = None,
    quantize: str = "none",
) -> Path | None:
    """Convert ONNX model to TFLite.

    Args:
        onnx_path: Path to ONNX model.
        output_path: Output path for TFLite model.
        quantize: Quantization mode: "none", "fp16", "int8_dynamic", "int8_full".

    Returns:
        Path to TFLite model, or None if conversion failed.
    """
    ready, missing = check_dependencies()
    if not ready:
        log.error(f"Missing dependencies: {', '.join(missing)}")
        log.error("Install with: pip install onnx onnx-tf tensorflow")
        return None

    import tempfile

    import onnx
    import tensorflow as tf
    from onnx_tf.backend import prepare

    onnx_path = Path(onnx_path)
    output_path = onnx_path.with_suffix(".tflite") if output_path is None else Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Converting {onnx_path} to TFLite...")

    # Step 1: ONNX -> TensorFlow SavedModel
    log.info("  Step 1: ONNX -> TensorFlow SavedModel")
    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)

    with tempfile.TemporaryDirectory() as tmpdir:
        saved_model_path = Path(tmpdir) / "saved_model"
        tf_rep.export_graph(str(saved_model_path))

        # Step 2: TensorFlow SavedModel -> TFLite
        log.info("  Step 2: TensorFlow SavedModel -> TFLite")
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_path))

        # Apply quantization
        if quantize == "fp16":
            log.info("  Applying FP16 quantization")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif quantize == "int8_dynamic":
            log.info("  Applying dynamic range INT8 quantization")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quantize == "int8_full":
            log.info("  Applying full INT8 quantization (requires representative dataset)")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            # Note: Full INT8 requires representative_dataset_gen
            # converter.representative_dataset = representative_dataset_gen

        tflite_model = converter.convert()

    # Save TFLite model
    output_path.write_bytes(tflite_model)
    log.info(f"  TFLite model saved to {output_path}")

    # Log size
    size_kb = output_path.stat().st_size / 1024
    log.info(f"  Model size: {size_kb:.1f} KB")

    return output_path


def validate_tflite(tflite_path: Path) -> dict:
    """Validate TFLite model.

    Args:
        tflite_path: Path to TFLite model.

    Returns:
        Validation results dictionary.
    """
    ready, missing = check_dependencies()
    if not ready:
        return {"valid": False, "error": f"Missing: {missing}"}

    import numpy as np
    import tensorflow as tf

    results = {"valid": False, "path": str(tflite_path)}

    try:
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        results["valid"] = True
        results["inputs"] = [
            {"name": d["name"], "shape": d["shape"].tolist(), "dtype": str(d["dtype"])}
            for d in input_details
        ]
        results["outputs"] = [
            {"name": d["name"], "shape": d["shape"].tolist(), "dtype": str(d["dtype"])}
            for d in output_details
        ]

        # Test inference with random input
        input_shape = input_details[0]["shape"]
        input_dtype = input_details[0]["dtype"]
        test_input = np.random.randn(*input_shape).astype(input_dtype)

        interpreter.set_tensor(input_details[0]["index"], test_input)
        interpreter.invoke()

        output = interpreter.get_tensor(output_details[0]["index"])
        results["inference_test"] = "passed"
        results["output_shape"] = output.shape

    except Exception as e:
        results["error"] = str(e)

    return results


def main() -> int:
    """Run TFLite conversion."""
    parser = argparse.ArgumentParser(description="Convert ONNX to TFLite")
    parser.add_argument(
        "--onnx",
        type=Path,
        help="Path to ONNX model",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Convert all ONNX models in input directory",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("artifacts/mobile"),
        help="Input directory with ONNX models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to same as input)",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        choices=["none", "fp16", "int8_dynamic", "int8_full"],
        default="none",
        help="Quantization mode",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate converted models",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s - %(message)s",
    )

    # Check dependencies first
    ready, missing = check_dependencies()
    if not ready:
        log.error("=" * 60)
        log.error("MISSING DEPENDENCIES")
        log.error("=" * 60)
        log.error(f"The following packages are required: {', '.join(missing)}")
        log.error("")
        log.error("Install with:")
        log.error("  pip install onnx onnx-tf tensorflow")
        log.error("")
        log.error("Note: This is a placeholder script. See docs/mobile_export.md")
        log.error("for detailed instructions on TFLite conversion.")
        log.error("=" * 60)
        return 1

    # Collect ONNX files to convert
    onnx_files: list[Path] = []

    if args.onnx:
        onnx_files.append(args.onnx)
    elif args.all:
        onnx_files = list(args.input_dir.glob("*.onnx"))

    if not onnx_files:
        log.error("No ONNX files found to convert")
        return 1

    log.info(f"Converting {len(onnx_files)} ONNX model(s) to TFLite")

    # Convert each file
    converted = []
    for onnx_path in onnx_files:
        output_dir = args.output_dir or onnx_path.parent
        output_path = output_dir / onnx_path.with_suffix(".tflite").name

        result = convert_onnx_to_tflite(
            onnx_path, output_path, quantize=args.quantize
        )

        if result:
            converted.append(result)

            if args.validate:
                validation = validate_tflite(result)
                if validation.get("valid"):
                    log.info("  ✓ Validation passed")
                else:
                    log.error(f"  ✗ Validation failed: {validation.get('error')}")

    log.info(f"\nConverted {len(converted)}/{len(onnx_files)} models")
    return 0 if len(converted) == len(onnx_files) else 1


if __name__ == "__main__":
    sys.exit(main())
