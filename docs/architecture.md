# Architecture: Real-Time Currency Recognition & Counterfeit Detection

## Overview

This document defines the technical architecture, module responsibilities, and
data contracts for the currency recognition pipeline.

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐    ┌───────────────────┐
│ FrameInput  │───▶│ QualityGate  │───▶│  NoteDetector   │───▶│  DenomClassifier  │
│ (raw RGB)   │    │ (warnings)   │    │ (ROI, aligned)  │    │  (denomination)   │
└─────────────┘    └──────────────┘    └────────┬────────┘    └───────────────────┘
                                                │
                                                ▼
                                       ┌────────────────────┐
                                       │ AuthenticityScorer │
                                       │ (risk, reasons)    │
                                       └────────────────────┘
                                                │
                                                ▼
                                       ┌────────────────────┐
                                       │   UnifiedResult    │
                                       └────────────────────┘
```

## Module Responsibilities

### `core/` — Schemas, Interfaces, Pipeline

| File | Responsibility |
|------|---------------|
| `schemas.py` | Input/output dataclasses: `FrameInput`, `DetectionResult`, `DenomResult`, `AuthScoreResult`, `QualityWarning`, `UnifiedResult` |
| `interfaces.py` | Abstract base classes: `NoteDetector`, `DenomClassifier`, `AuthenticityScorer`, `QualityGate` |
| `pipeline.py` | `UnifiedPipeline` orchestrating all stages |

### `cv/` — Computer Vision

| File | Responsibility |
|------|---------------|
| `detector.py` | `NoteDetector` implementations: `StubNoteDetector`, `CenterCropDetector` |
| `quality.py` | `QualityGate` implementations: `BasicQualityGate`, `StrictQualityGate`, `StubQualityGate` |
| `preprocess.py` | Image preprocessing utilities |

### `ml/` — Machine Learning

| File | Responsibility |
|------|---------------|
| `classifier.py` | `DenomClassifier` implementations: `BaselineDenomClassifier`, `StubDenomClassifier` |
| `scorer.py` | `AuthenticityScorer` implementations: `BaselineAuthenticityScorer`, `HeuristicAuthenticityScorer`, `StubAuthenticityScorer` |
| `features.py` | Feature extraction from images |
| `train.py` | Training pipeline |
| `evaluate.py` | Basic evaluation metrics |
| `metrics.py` | Comprehensive metrics: accuracy, top-k, confusion matrix, AUROC, PR-AUC, FPR@TPR, ECE |
| `calibration.py` | Score calibration: temperature scaling, isotonic regression, Platt scaling |
| `report.py` | JSON report generation with condition breakdowns |
| `export_onnx.py` | ONNX export for on-device deployment |
| `infer.py` | Legacy `CurrencyRecognizer` wrapper |

### `data/` — Data Management

| File | Responsibility |
|------|---------------|
| `synthetic.py` | Synthetic dataset generation |
| `dataset.py` | Dataset loading and label parsing |

### `backend/` — Optional API

| File | Responsibility |
|------|---------------|
| `app.py` | FastAPI inference service |

---

## Interface Definitions

### NoteDetector

```python
class NoteDetector(ABC):
    @abstractmethod
    def detect(self, frame: FrameInput) -> DetectionResult:
        """Detect and extract currency note from the input frame."""
        ...
```

**Input:** `FrameInput` — raw RGB image (H, W, 3), float32 [0, 1]

**Output:** `DetectionResult`
- `detected: bool` — whether a note was found
- `bbox: BoundingBox | None` — bounding box in pixel coords
- `cropped_rgb: np.ndarray | None` — aligned note image
- `detection_confidence: float` — confidence score

### DenomClassifier

```python
class DenomClassifier(ABC):
    @abstractmethod
    def classify(self, detection: DetectionResult) -> DenomResult:
        """Classify the denomination of a detected note."""
        ...
```

**Input:** `DetectionResult` with `cropped_rgb`

**Output:** `DenomResult`
- `denomination: int` — predicted value (e.g., 100)
- `currency_code: str` — ISO 4217 code (e.g., "INR")
- `confidence: float` — classification confidence
- `top_k: tuple[tuple[int, float], ...]` — top-K alternatives

### AuthenticityScorer

```python
class AuthenticityScorer(ABC):
    @abstractmethod
    def score(self, detection: DetectionResult) -> AuthScoreResult:
        """Score the counterfeit risk of a detected note."""
        ...
```

**Input:** `DetectionResult` with `cropped_rgb`

**Output:** `AuthScoreResult`
- `risk_score: float` — counterfeit risk in [0, 1]
- `is_authentic: bool` — recommendation (risk < threshold)
- `confidence: float` — confidence in the score
- `reasons: tuple[CounterfeitReason, ...]` — explanations

### QualityGate

```python
class QualityGate(ABC):
    @abstractmethod
    def assess(self, frame: FrameInput, detection: DetectionResult | None = None) -> list[QualityWarning]:
        """Assess the quality of the input frame."""
        ...
```

**Input:** `FrameInput`, optionally `DetectionResult`

**Output:** `list[QualityWarning]`
- `issue: QualityIssue` — enum (BLUR, LOW_LIGHT, etc.)
- `severity: float` — severity in [0, 1]
- `message: str` — user-facing message

---

## Data Contracts

### FrameInput

```python
@dataclass(frozen=True)
class FrameInput:
    rgb: np.ndarray           # (H, W, 3), float32, [0..1]
    timestamp_ms: int | None  # capture timestamp
    source_path: Path | None  # original file path
    camera_id: str | None     # multi-camera ID
```

### UnifiedResult

```python
@dataclass
class UnifiedResult:
    denomination: int                    # predicted denomination
    confidence: float                    # classification confidence
    authenticity_risk_score: float       # counterfeit risk [0, 1]
    reasons: list[CounterfeitReason]     # explanations for risk
    quality_warnings: list[QualityWarning]  # quality issues
    success: bool                        # pipeline success
    error_message: str | None            # error if failed
```

**JSON serialization:**

```json
{
  "denomination": 100,
  "confidence": 0.95,
  "authenticity_risk_score": 0.02,
  "reasons": [],
  "quality_warnings": [
    {"issue": "blur", "severity": 0.3, "message": "Image appears blurry"}
  ],
  "success": true,
  "error_message": null
}
```

---

## Pipeline Flow

```python
from currency_guard.core import UnifiedPipeline
from currency_guard.cv import StubNoteDetector, BasicQualityGate
from currency_guard.ml import BaselineDenomClassifier, BaselineAuthenticityScorer

# Build pipeline
pipeline = UnifiedPipeline(
    detector=StubNoteDetector(),
    classifier=BaselineDenomClassifier.from_pickle("artifacts/denom_pipeline.pkl"),
    scorer=BaselineAuthenticityScorer.from_pickle("artifacts/counterfeit_pipeline.pkl"),
    quality_gate=BasicQualityGate(),
)

# Process image
result = pipeline.process_image_path(Path("image.png"))
print(result.to_dict())
```

---

## Extensibility

To replace a component:

1. Implement the abstract interface (e.g., `class YOLODetector(NoteDetector)`)
2. Inject into `UnifiedPipeline`
3. No changes needed to orchestration logic

This allows swapping stub → baseline → CNN → transformer without breaking the pipeline.

---

## Evaluation Metrics

### Denomination Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall classification accuracy |
| Top-K Accuracy | Accuracy when correct class is in top K predictions |
| Per-Class Accuracy | Breakdown by denomination class |
| Confusion Matrix | NxN matrix of predicted vs actual labels |

### Authenticity Metrics

| Metric | Description |
|--------|-------------|
| AUROC | Area Under ROC Curve (rank-based) |
| PR-AUC | Area Under Precision-Recall Curve |
| FPR @ TPR | False positive rate at fixed true positive rates (0.90, 0.95, 0.99) |
| TPR @ FPR | True positive rate at fixed false positive rates (0.01, 0.05, 0.10) |
| ECE | Expected Calibration Error (lower is better) |
| Brier Score | Mean squared error of probability estimates |

### Condition Breakdowns

Metrics can be broken down by:
- **Lighting**: daylight, indoor_bright, indoor_dim, fluorescent
- **Device**: iphone14, pixel7, samsung_s23, budget_android
- **Quality**: high, medium, low

---

## Calibration

Score calibration ensures predicted probabilities match empirical frequencies.

### Methods

| Method | Description |
|--------|-------------|
| Temperature Scaling | Scales logits by learned temperature T: `sigmoid(logit/T)` |
| Isotonic Regression | Learns monotonic mapping using pool-adjacent-violators |
| Platt Scaling | Fits sigmoid: `1 / (1 + exp(As + B))` |

### Auto-Calibration

`auto_calibrate()` tries all methods and selects the one with lowest ECE.

### Usage

```python
from currency_guard.ml import fit_calibrator, evaluate_calibration

# Fit calibrator on validation data
calibrator = fit_calibrator(y_true, y_score, method="temperature")

# Evaluate improvement
diagnostics = evaluate_calibration(y_true, y_score, calibrator)
print(f"ECE: {diagnostics.ece_before:.4f} → {diagnostics.ece_after:.4f}")

# Apply to new predictions
y_calibrated = calibrator.calibrate(y_score_new)
```

---

## Report Generation

Generate comprehensive JSON reports:

```python
from currency_guard.ml import generate_report, print_report_summary

report = generate_report(
    y_true_denom=y_denom,
    y_pred_denom=predictions,
    y_true_auth=y_auth,
    y_score_auth=risk_scores,
    conditions={"lighting": lighting_labels, "device": device_labels},
    calibration_method="auto",
)

print_report_summary(report)
report.to_json(Path("reports/evaluation.json"))
```

### Report Structure

```json
{
  "metadata": {"model_name": "...", "model_version": "...", "timestamp": "..."},
  "denomination": {"accuracy": 0.95, "confusion_matrix": [...], ...},
  "authenticity": {"auroc": 0.99, "ece": 0.02, "fpr_at_tpr": {...}, ...},
  "calibration": {"ece_before": 0.15, "ece_after": 0.02, "temperature": 1.2},
  "condition_breakdown": {"by_lighting": {...}, "by_device": {...}},
  "operating_points": [{"threshold": 0.5, "tpr": 0.95, "fpr": 0.02}, ...],
  "recommended_thresholds": {"optimal_youden": 0.45, "high_recall_95": 0.3, ...}
}
```
