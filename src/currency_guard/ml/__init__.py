"""ML training, evaluation, export, inference wrappers.

Exports:
  - DenomClassifier implementations: BaselineDenomClassifier, CNNDenomClassifier, StubDenomClassifier
  - AuthenticityScorer implementations: BaselineAuthenticityScorer, CNNAuthenticityScorer, HeuristicAuthenticityScorer, StubAuthenticityScorer
  - CurrencyRecognizer: Legacy inference wrapper
  - Prediction: Legacy prediction schema
  - CNN utilities (requires torch): CNNConfig, TrainingConfig, train_denom_model, train_auth_model
  - Metrics: DenomMetrics, AuthMetrics, compute_denom_metrics, compute_auth_metrics
  - Calibration: TemperatureScaling, IsotonicRegression, PlattScaling, fit_calibrator
  - Report: EvaluationReport, generate_report, print_report_summary
  - Mobile Export: ModelCard, export_models_to_onnx, validate_onnx
"""

from currency_guard.ml.classifier import (
    BaselineDenomClassifier,
    CNNDenomClassifier,
    StubDenomClassifier,
)
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.ml.schemas import Prediction
from currency_guard.ml.scorer import (
    BaselineAuthenticityScorer,
    CNNAuthenticityScorer,
    HeuristicAuthenticityScorer,
    StubAuthenticityScorer,
)
from currency_guard.ml.metrics import (
    AuthMetrics,
    ConditionBreakdown,
    DenomMetrics,
    compute_auth_metrics,
    compute_denom_metrics,
    compute_ece,
    compute_fpr_at_tpr,
    compute_optimal_threshold,
    compute_pr_auc,
    compute_roc_auc,
    compute_tpr_at_fpr,
    get_operating_points,
    select_threshold,
)
from currency_guard.ml.calibration import (
    CalibrationDiagnostics,
    IsotonicRegression,
    PlattScaling,
    TemperatureScaling,
    auto_calibrate,
    evaluate_calibration,
    fit_calibrator,
)
from currency_guard.ml.report import (
    EvaluationReport,
    generate_report,
    print_report_summary,
)
from currency_guard.ml.export_mobile import (
    ExportBundle,
    ModelCard,
    compute_file_sha256,
    export_models_to_onnx,
    simplify_onnx,
    validate_onnx,
)

__all__ = [
    # Denomination classifiers
    "BaselineDenomClassifier",
    "CNNDenomClassifier",
    "StubDenomClassifier",
    # Authenticity scorers
    "BaselineAuthenticityScorer",
    "CNNAuthenticityScorer",
    "HeuristicAuthenticityScorer",
    "StubAuthenticityScorer",
    # Legacy
    "CurrencyRecognizer",
    "Prediction",
    # Metrics
    "DenomMetrics",
    "AuthMetrics",
    "ConditionBreakdown",
    "compute_denom_metrics",
    "compute_auth_metrics",
    "compute_roc_auc",
    "compute_pr_auc",
    "compute_ece",
    "compute_fpr_at_tpr",
    "compute_tpr_at_fpr",
    "compute_optimal_threshold",
    "select_threshold",
    "get_operating_points",
    # Calibration
    "TemperatureScaling",
    "IsotonicRegression",
    "PlattScaling",
    "CalibrationDiagnostics",
    "fit_calibrator",
    "evaluate_calibration",
    "auto_calibrate",
    # Report
    "EvaluationReport",
    "generate_report",
    "print_report_summary",
    # Mobile Export
    "ModelCard",
    "ExportBundle",
    "export_models_to_onnx",
    "validate_onnx",
    "simplify_onnx",
    "compute_file_sha256",
]

