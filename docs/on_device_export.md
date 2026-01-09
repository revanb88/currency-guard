# On-device Export Notes (ONNX → TFLite/CoreML)

> **Full Documentation:** See [docs/mobile_export.md](mobile_export.md) for comprehensive export instructions.

## Quick Start

```bash
# 1. Train CNN models
python scripts/train_cnn.py

# 2. Export to ONNX with model cards
python scripts/export_mobile.py --validate

# 3. Convert to TFLite (Android)
python scripts/convert_tflite.py --all --quantize fp16

# 4. Convert to CoreML (iOS) - see mobile_export.md
```

## Export Pipeline

```
PyTorch (.pt) → ONNX (.onnx) → TFLite (.tflite) / CoreML (.mlmodel)
```

## Available Scripts

| Script | Description |
|--------|-------------|
| `scripts/export_mobile.py` | PyTorch → ONNX export with model cards |
| `scripts/convert_tflite.py` | ONNX → TFLite conversion |
| `scripts/export.py` | Legacy sklearn pipeline → ONNX |

## Output Artifacts

```
artifacts/mobile/
├── denom_v1.0.0.onnx        # Denomination classifier
├── denom_v1.0.0_card.json   # Model metadata
├── auth_v1.0.0.onnx         # Authenticity scorer
├── auth_v1.0.0_card.json    # Model metadata
└── manifest.json            # Bundle manifest
```

## Acceptance Criteria

| Metric | Target |
|--------|--------|
| Latency | < 50ms per frame |
| Memory | < 150MB peak |
| Model Size | < 30MB (quantized) |
| Accuracy Drop | < 1% post-quantization |

## Quantization Options

| Mode | Size Reduction | Accuracy Impact |
|------|----------------|-----------------|
| FP16 | ~50% | Minimal |
| INT8 Dynamic | ~75% | Low |
| INT8 Full | ~75% | Requires calibration |

## Model Card Example

```json
{
  "model_name": "currency_guard_denom",
  "model_version": "1.0.0",
  "architecture": "SimpleCNN",
  "input_shape": [3, 64, 128],
  "output_shape": [5],
  "num_parameters": 245789,
  "onnx_sha256": "abc123...",
  "labels": ["10", "20", "50", "100", "200"]
}
```

See [mobile_export.md](mobile_export.md) for:
- Detailed conversion instructions
- Troubleshooting guide
- Android/iOS integration examples
- Performance optimization tips

