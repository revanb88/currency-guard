# Mobile inference module (stubs)

This directory is intentionally a **stub** to define boundaries for future Android/iOS integration.

## Expected on-device interface

Inputs:
- camera frame (RGB)
- optional device metadata (camera intrinsics, exposure, ISO)

Outputs:
- `denomination` (int)
- `denomination_confidence` (0..1)
- `counterfeit_risk` (0..1)
- optional: quality gate signals (blur/lighting/partial ROI)

## Model formats

This scaffold exports **ONNX** (from sklearn) as a portability demo.

For production mobile deployment you will typically:
- Train in PyTorch/TensorFlow → export to ONNX
- Convert:
  - Android: ONNX → TFLite (or use NNAPI-compatible TFLite directly)
  - iOS: ONNX → CoreML
- Apply quantization (INT8 / FP16) to hit latency + size targets

See `docs/on_device_export.md`.

