# Mobile Export Guide

This document covers exporting PyTorch models to mobile formats (ONNX, TFLite, CoreML).

## Overview

```
┌─────────────┐     ┌──────────┐     ┌──────────┐
│  PyTorch    │────▶│   ONNX   │────▶│  TFLite  │ (Android)
│  .pt / .pth │     │   .onnx  │     │  .tflite │
└─────────────┘     └────┬─────┘     └──────────┘
                         │
                         ▼
                    ┌──────────┐
                    │  CoreML  │ (iOS)
                    │ .mlmodel │
                    └──────────┘
```

## Quick Start

### 1. Export PyTorch to ONNX

```bash
# Train CNN models first
python scripts/train_cnn.py

# Export to ONNX
python scripts/export_mobile.py \
    --denom-checkpoint artifacts/denom_cnn.pt \
    --auth-checkpoint artifacts/auth_cnn.pt \
    --output-dir artifacts/mobile \
    --version 1.0.0 \
    --validate
```

Output:
```
artifacts/mobile/
├── denom_v1.0.0.onnx        # Denomination classifier
├── denom_v1.0.0_card.json   # Model card metadata
├── auth_v1.0.0.onnx         # Authenticity scorer
├── auth_v1.0.0_card.json    # Model card metadata
└── manifest.json            # Bundle manifest
```

### 2. Convert to TFLite (Android)

```bash
# Install dependencies
pip install onnx onnx-tf tensorflow

# Convert
python scripts/convert_tflite.py \
    --all \
    --input-dir artifacts/mobile \
    --quantize fp16 \
    --validate
```

### 3. Convert to CoreML (iOS)

```bash
# Install coremltools
pip install coremltools

# Convert (Python script)
python -c "
import coremltools as ct
import onnx

# Load ONNX
onnx_model = onnx.load('artifacts/mobile/denom_v1.0.0.onnx')

# Convert to CoreML
mlmodel = ct.converters.onnx.convert(
    onnx_model,
    minimum_ios_deployment_target='15.0'
)

# Save
mlmodel.save('artifacts/mobile/denom_v1.0.0.mlmodel')
"
```

---

## Detailed Instructions

### PyTorch → ONNX Export

The `export_mobile.py` script handles:

1. **Model Loading**: Loads PyTorch checkpoint with configuration
2. **ONNX Export**: Uses `torch.onnx.export()` with configurable opset
3. **Graph Simplification**: Optional optimization via `onnx-simplifier`
4. **Model Card Generation**: Creates versioned metadata JSON
5. **Validation**: Optional inference test with sample input

**Key Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--opset-version` | ONNX opset version | 13 |
| `--no-simplify` | Skip graph simplification | False |
| `--validate` | Run inference validation | False |
| `--version` | Model version string | 1.0.0 |

**Example Model Card:**

```json
{
  "model_name": "currency_guard_denom",
  "model_version": "1.0.0",
  "model_type": "denomination",
  "architecture": "SimpleCNN",
  "input_shape": [3, 64, 128],
  "output_shape": [5],
  "num_parameters": 245789,
  "export_format": "onnx",
  "opset_version": 13,
  "onnx_sha256": "abc123...",
  "preprocessing": {
    "normalize": true,
    "input_range": "[0, 1]",
    "color_format": "RGB",
    "resize": [64, 128]
  },
  "labels": ["10", "20", "50", "100", "200"]
}
```

### ONNX → TFLite Conversion

**Dependencies:**

```bash
pip install onnx onnx-tf tensorflow
```

**Conversion Pipeline:**

```
ONNX → TensorFlow SavedModel → TFLite
```

**Quantization Options:**

| Mode | Description | Size Reduction |
|------|-------------|----------------|
| `none` | No quantization (FP32) | 0% |
| `fp16` | Half precision floats | ~50% |
| `int8_dynamic` | Dynamic range quantization | ~75% |
| `int8_full` | Full integer quantization | ~75% |

**Manual Conversion (if script fails):**

```python
import onnx
import tensorflow as tf
from onnx_tf.backend import prepare

# Step 1: ONNX → TensorFlow SavedModel
onnx_model = onnx.load("model.onnx")
tf_rep = prepare(onnx_model)
tf_rep.export_graph("saved_model")

# Step 2: TensorFlow → TFLite
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # FP16
tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)
```

**Full INT8 Quantization:**

Requires a representative dataset:

```python
def representative_dataset_gen():
    for _ in range(100):
        # Generate representative inputs
        yield [np.random.randn(1, 3, 64, 128).astype(np.float32)]

converter.representative_dataset = representative_dataset_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

### ONNX → CoreML Conversion

**Dependencies:**

```bash
pip install coremltools
```

**Basic Conversion:**

```python
import coremltools as ct
import onnx

# Load ONNX model
onnx_model = onnx.load("model.onnx")

# Convert to CoreML
mlmodel = ct.converters.onnx.convert(
    onnx_model,
    minimum_ios_deployment_target='15.0'
)

# Add metadata
mlmodel.author = "CurrencyGuard Team"
mlmodel.short_description = "Currency denomination classifier"
mlmodel.version = "1.0.0"

# Save
mlmodel.save("model.mlmodel")
```

**With Quantization (FP16):**

```python
mlmodel = ct.converters.onnx.convert(
    onnx_model,
    convert_to="mlprogram",  # Required for FP16
    compute_precision=ct.precision.FLOAT16,
    minimum_ios_deployment_target='15.0'
)
```

**Neural Engine Optimization:**

```python
mlmodel = ct.converters.onnx.convert(
    onnx_model,
    convert_to="mlprogram",
    compute_units=ct.ComputeUnit.ALL,  # CPU + GPU + Neural Engine
    minimum_ios_deployment_target='16.0'
)
```

---

## Performance Guidelines

### Target Metrics

| Metric | Target | Notes |
|--------|--------|-------|
| Latency | < 50ms | Per frame on mid-tier device |
| Memory | < 150MB | Peak usage |
| Model Size | < 30MB | Quantized |
| Accuracy Drop | < 1% | Post-quantization |

### Optimization Tips

1. **Use appropriate quantization**
   - FP16: Good balance of size/accuracy
   - INT8: Maximum compression, requires calibration

2. **Profile on target devices**
   - Android: Use TFLite Benchmark Tool
   - iOS: Use Xcode Instruments

3. **Consider model architecture**
   - Depthwise separable convolutions (MobileNet)
   - Inverted residuals (EfficientNet)
   - Squeeze-and-excitation blocks

4. **Batch vs. Single inference**
   - Mobile typically uses batch_size=1
   - Use dynamic axes for flexibility

---

## Troubleshooting

### Common ONNX Issues

**Unsupported Operations:**

```
RuntimeError: Unsupported operator: aten::adaptive_avg_pool2d
```

Solution: Use fixed-size pooling or update opset version.

**Dynamic Shapes:**

```
INVALID_GRAPH: This model has dynamic shapes
```

Solution: Export with `dynamic_axes=None` or specify concrete shapes.

### TFLite Issues

**onnx-tf Compatibility:**

If `onnx-tf` fails, try:
1. Update to latest versions
2. Simplify ONNX first: `pip install onnxsim`
3. Use lower opset version (11 instead of 13)

**Unsupported TF Operations:**

```
Flex ops: TensorListStack, TensorListReserve
```

Solution: Enable TF Select ops or modify model architecture.

### CoreML Issues

**iOS Version Compatibility:**

Different iOS versions support different operations:
- iOS 13: Basic CNN operations
- iOS 14: Transformer attention
- iOS 15: Enhanced ML Compute
- iOS 16: Full Neural Engine support

---

## Integration Examples

### Android (Kotlin)

```kotlin
// Load TFLite model
val model = Interpreter(loadModelFile("denom_v1.0.0.tflite"))

// Prepare input
val input = Array(1) { Array(3) { Array(64) { FloatArray(128) } } }
// ... fill with preprocessed image data

// Run inference
val output = Array(1) { FloatArray(5) }
model.run(input, output)

// Get prediction
val denomination = output[0].indices.maxByOrNull { output[0][it] } ?: 0
```

### iOS (Swift)

```swift
import CoreML

// Load model
let config = MLModelConfiguration()
config.computeUnits = .all
let model = try! DenomClassifier(configuration: config)

// Prepare input
let input = try! MLMultiArray(shape: [1, 3, 64, 128], dataType: .float32)
// ... fill with preprocessed image data

// Run inference
let output = try! model.prediction(input: input)
let denomination = output.denomination
```

---

## Versioning Strategy

Models are versioned using semantic versioning:

```
v{MAJOR}.{MINOR}.{PATCH}

MAJOR: Breaking changes (input/output format)
MINOR: Performance improvements, new features
PATCH: Bug fixes, minor tweaks
```

Each export creates:
- `model_v{version}.onnx` - ONNX model
- `model_v{version}_card.json` - Model metadata
- `manifest.json` - Bundle manifest with checksums

This enables:
- Reproducible deployments
- A/B testing between versions
- Rollback capability
- Audit trail
