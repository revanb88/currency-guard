# Real-Time Currency Recognition & Counterfeit Detection (Scaffold)

Mobile camera frames → **denomination** → **authenticity risk score**.

This repository is a **production-grade scaffold**: it runs end-to-end using **synthetic placeholder data** so you can validate the plumbing (data → train → eval → export → inference) before integrating real datasets/models.

## Quickstart

### 1) Setup

```bash
cd Scripts/Cursor-demo/Project01
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

### 2) Create synthetic dataset

```bash
python scripts/ingest_synth.py --config configs/train.yaml
```

### 3) Train

```bash
python scripts/train.py --config configs/train.yaml
```

### 4) Basic Evaluation

```bash
python scripts/eval.py --config configs/train.yaml
```

### 5) Comprehensive Evaluation & Calibration

```bash
python scripts/evaluate_metrics.py --output-dir reports/
```

This generates:
- **Denomination metrics**: accuracy, top-k, confusion matrix
- **Authenticity metrics**: AUROC, PR-AUC, FPR@TPR, ECE calibration
- **Condition breakdowns**: by lighting, device, quality
- **Score calibration**: temperature scaling / isotonic regression
- **JSON reports**: `reports/evaluation_report.json`

### 6) Train CNN Models (Optional)

```bash
# Install torch: pip install torch torchvision
python scripts/train_cnn.py
```

### 7) Export to ONNX (legacy sklearn pipelines)

```bash
python scripts/export.py --config configs/export.yaml
```

### 8) Export CNN to ONNX for Mobile

```bash
python scripts/export_mobile.py \
    --denom-checkpoint artifacts/denom_cnn.pt \
    --auth-checkpoint artifacts/auth_cnn.pt \
    --output-dir artifacts/mobile \
    --validate
```

This creates versioned ONNX models with model card metadata:
```
artifacts/mobile/
├── denom_v1.0.0.onnx        # Denomination classifier
├── denom_v1.0.0_card.json   # Model metadata
├── auth_v1.0.0.onnx         # Authenticity scorer
├── auth_v1.0.0_card.json    # Model metadata
└── manifest.json            # Bundle manifest with checksums
```

### 9) Convert to TFLite/CoreML

```bash
# TFLite (Android): pip install onnx onnx-tf tensorflow
python scripts/convert_tflite.py --all --quantize fp16

# CoreML (iOS): See docs/mobile_export.md
```

### 10) Demo CLI

```bash
# Single image with rich console output
python scripts/demo_cli.py image --input data/synth/images/denom_100/auth_00001.png

# Batch folder processing with JSON output
python scripts/demo_cli.py folder --input data/synth/images/denom_50 --output results/

# Video processing (requires opencv-python)
python scripts/demo_cli.py video --input video.mp4 --output results/ --frame-interval 30

# With annotated images
python scripts/demo_cli.py folder --input images/ --output results/ --annotate
```

### 11) FastAPI Server

```bash
# Install backend dependencies
pip install -e ".[backend]"

# Run server
python -m currency_guard.backend.app --config configs/demo.yaml --host 0.0.0.0 --port 8000

# API docs at http://localhost:8000/docs
```

## What you get in this scaffold

- **Core CV pipeline (stubs + minimal preprocessing)**: `src/currency_guard/cv/`
- **ML training/eval/export/inference wrappers**: `src/currency_guard/ml/`
- **Comprehensive metrics**: accuracy, top-k, confusion matrix, AUROC, PR-AUC, FPR@TPR, ECE
- **Score calibration**: temperature scaling, isotonic regression, Platt scaling
- **Report generation**: JSON reports with condition breakdowns and threshold recommendations
- **Mobile export**: PyTorch → ONNX with model cards, TFLite/CoreML conversion guides
- **Demo application**: CLI for image/folder/video inference with JSON output & annotated images
- **FastAPI server**: REST API with OpenAPI docs, request/response schemas, versioning
- **Synthetic data generator** (no external dataset required): `src/currency_guard/data/synthetic.py`
- **Mobile inference module stubs**: `src/currency_guard/mobile/`
- **Config via YAML**: `configs/`
- **Logging**: structured, consistent logging across scripts
- **Quality gates**: `ruff`, `black`, `pytest`, `pre-commit`, CI workflow

## Repository layout

```text
Project01/
  configs/                 # YAML configs (train/export/demo)
  data/                    # generated locally (gitignored)
  docs/                    # architecture + data contracts + export notes
  scripts/                 # CLI entry scripts
  src/currency_guard/      # main python package (src layout)
  tests/                   # unit tests
```

## Mobile Deployment (ONNX → TFLite / CoreML)

This scaffold provides full mobile export support:

| Script | Description |
|--------|-------------|
| `scripts/export_mobile.py` | PyTorch CNN → ONNX with model cards |
| `scripts/convert_tflite.py` | ONNX → TFLite conversion |
| `scripts/export.py` | Legacy sklearn → ONNX |

Documentation:
- `docs/mobile_export.md` — Full export guide with troubleshooting
- `docs/on_device_export.md` — Quick reference

## TODO for real-world readiness

- Replace synthetic generator with real data ingestion + labeling
- Add proper note detection (ROI extraction) and alignment
- Replace baseline features + logistic regression with a compact CNN / ViT-lite
- Add monitoring + model update channel (offline-first) and drift checks

## Sample Evaluation Report

After running `scripts/evaluate_metrics.py`, you get reports like:

```json
{
  "metadata": {"model_name": "currency_guard", "model_version": "1.0.0"},
  "denomination": {"accuracy": 0.225, "top_k_accuracy": {"1": 0.225, "3": 0.55}},
  "authenticity": {"auroc": 1.0, "pr_auc": 0.99, "ece": 0.02, "fpr_at_tpr": {"0.95": 0.0}},
  "calibration": {"ece_before": 0.20, "ece_after": 0.0, "temperature": 1.19},
  "condition_breakdown": {"by_lighting": {"daylight": {"auroc": 1.0}}},
  "recommended_thresholds": {"optimal_youden": 0.5, "high_recall_95": 0.3}
}
```

