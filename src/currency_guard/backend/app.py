"""FastAPI inference server for currency recognition.

Usage:
    # Run server
    python -m currency_guard.backend.app --config configs/demo.yaml

    # Or with uvicorn directly
    uvicorn currency_guard.backend.app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health           - Health check
    GET  /version          - Model and API version info
    POST /predict          - Single image prediction
    POST /predict/batch    - Batch image prediction
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from currency_guard.config import load_config
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.utils.paths import repo_root_from_file
from currency_guard.version import __version__

log = logging.getLogger(__name__)

# Try to import FastAPI dependencies
try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    FastAPI = None  # type: ignore[assignment, misc]
    File = None  # type: ignore[assignment, misc]
    UploadFile = Any  # type: ignore[misc, assignment]
    HTTPException = Exception  # type: ignore[assignment, misc]
    BaseModel = object  # type: ignore[assignment, misc]
    Field = lambda *args, **kwargs: None  # type: ignore[assignment, misc]


# ---------------------------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------------------------


if FASTAPI_AVAILABLE:

    class PredictionRequest(BaseModel):
        """Request schema for prediction endpoint (metadata only)."""

        include_confidence: bool = Field(default=True, description="Include confidence scores")
        risk_threshold: float = Field(default=0.3, description="Risk threshold for authentic classification")

    class QualityWarning(BaseModel):
        """Quality warning schema."""

        issue: str = Field(..., description="Warning type (blur, low_light, etc.)")
        severity: float = Field(..., description="Severity score [0, 1]")
        message: str = Field(..., description="Human-readable message")

    class CounterfeitReason(BaseModel):
        """Counterfeit reason schema."""

        feature: str = Field(..., description="Feature name")
        contribution: float = Field(..., description="Contribution to risk score")
        description: str = Field(..., description="Human-readable explanation")

    class PredictionResponse(BaseModel):
        """Response schema for single prediction."""

        # Model info
        model_version: str = Field(..., description="Model version")
        api_version: str = Field(default="1.0.0", description="API version")

        # Prediction results
        denomination: int = Field(..., description="Predicted denomination value")
        currency_code: str = Field(default="INR", description="Currency ISO code")
        confidence: float = Field(..., description="Classification confidence [0, 1]")

        # Authenticity
        risk_score: float = Field(..., description="Counterfeit risk score [0, 1]")
        is_authentic: bool = Field(..., description="True if risk < threshold")
        authenticity_label: str = Field(..., description="AUTHENTIC, SUSPICIOUS, or COUNTERFEIT")

        # Additional info
        warnings: list[QualityWarning] = Field(default_factory=list, description="Quality warnings")
        reasons: list[CounterfeitReason] = Field(default_factory=list, description="Risk factors")

        # Timing
        processing_time_ms: float = Field(..., description="Processing time in milliseconds")
        timestamp: str = Field(..., description="Prediction timestamp (ISO 8601)")

    class BatchPredictionResponse(BaseModel):
        """Response schema for batch prediction."""

        model_version: str = Field(..., description="Model version")
        api_version: str = Field(default="1.0.0", description="API version")
        total_images: int = Field(..., description="Number of images processed")
        total_time_ms: float = Field(..., description="Total processing time")
        predictions: list[PredictionResponse] = Field(..., description="Individual predictions")

        # Summary
        summary: dict = Field(default_factory=dict, description="Batch summary statistics")

    class HealthResponse(BaseModel):
        """Health check response."""

        status: str = Field(..., description="Service status")
        model_loaded: bool = Field(..., description="Whether model is loaded")
        version: str = Field(..., description="Service version")

    class VersionResponse(BaseModel):
        """Version information response."""

        api_version: str = Field(..., description="API version")
        model_version: str = Field(..., description="Model version")
        package_version: str = Field(..., description="Package version")


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------


def create_app() -> Any:
    """Create FastAPI application."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI not available. Install: pip install -e '.[backend]'")

    app = FastAPI(
        title="Currency Guard API",
        description="Real-time currency recognition and counterfeit detection",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize state
    app.state.recognizer = None
    app.state.model_version = __version__

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        """Health check endpoint."""
        return HealthResponse(
            status="ok" if app.state.recognizer else "degraded",
            model_loaded=app.state.recognizer is not None,
            version=__version__,
        )

    @app.get("/version", response_model=VersionResponse, tags=["System"])
    async def version() -> VersionResponse:
        """Get version information."""
        return VersionResponse(
            api_version="1.0.0",
            model_version=app.state.model_version,
            package_version=__version__,
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    async def predict(
        file: UploadFile = File(..., description="Image file (PNG, JPG, etc.)"),
        risk_threshold: float = 0.3,
    ) -> PredictionResponse:
        """Predict denomination and authenticity from an image.

        Upload an image file and receive:
        - Denomination prediction with confidence
        - Counterfeit risk score
        - Quality warnings
        - Explanation reasons (if suspicious)

        Returns JSON with prediction results.
        """
        if not app.state.recognizer:
            raise HTTPException(status_code=503, detail="Model not loaded")

        # Read image
        try:
            from PIL import Image

            data = await file.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            x = np.asarray(img).astype(np.float32) / 255.0
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

        # Run inference
        start_time = time.time()
        try:
            pred = app.state.recognizer.predict_rgb01(x)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
        processing_time = (time.time() - start_time) * 1000

        # Determine authenticity label
        if pred.counterfeit_risk < 0.3:
            authenticity_label = "AUTHENTIC"
        elif pred.counterfeit_risk < 0.7:
            authenticity_label = "SUSPICIOUS"
        else:
            authenticity_label = "COUNTERFEIT"

        return PredictionResponse(
            model_version=app.state.model_version,
            denomination=pred.denomination,
            confidence=round(pred.denomination_confidence, 4),
            risk_score=round(pred.counterfeit_risk, 4),
            is_authentic=pred.counterfeit_risk < risk_threshold,
            authenticity_label=authenticity_label,
            warnings=[],
            reasons=[],
            processing_time_ms=round(processing_time, 2),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    async def predict_batch(
        files: list[UploadFile] = File(..., description="Multiple image files"),
        risk_threshold: float = 0.3,
    ) -> BatchPredictionResponse:
        """Batch prediction for multiple images.

        Upload multiple image files and receive predictions for all.
        Limited to 50 images per request.
        """
        if not app.state.recognizer:
            raise HTTPException(status_code=503, detail="Model not loaded")

        if len(files) > 50:
            raise HTTPException(status_code=400, detail="Maximum 50 images per batch")

        predictions: list[PredictionResponse] = []
        total_start = time.time()

        for file in files:
            try:
                from PIL import Image

                data = await file.read()
                img = Image.open(io.BytesIO(data)).convert("RGB")
                x = np.asarray(img).astype(np.float32) / 255.0

                start_time = time.time()
                pred = app.state.recognizer.predict_rgb01(x)
                processing_time = (time.time() - start_time) * 1000

                if pred.counterfeit_risk < 0.3:
                    authenticity_label = "AUTHENTIC"
                elif pred.counterfeit_risk < 0.7:
                    authenticity_label = "SUSPICIOUS"
                else:
                    authenticity_label = "COUNTERFEIT"

                predictions.append(PredictionResponse(
                    model_version=app.state.model_version,
                    denomination=pred.denomination,
                    confidence=round(pred.denomination_confidence, 4),
                    risk_score=round(pred.counterfeit_risk, 4),
                    is_authentic=pred.counterfeit_risk < risk_threshold,
                    authenticity_label=authenticity_label,
                    warnings=[],
                    reasons=[],
                    processing_time_ms=round(processing_time, 2),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ))
            except Exception as e:
                log.warning(f"Error processing {file.filename}: {e}")
                # Include error result
                predictions.append(PredictionResponse(
                    model_version=app.state.model_version,
                    denomination=0,
                    confidence=0.0,
                    risk_score=1.0,
                    is_authentic=False,
                    authenticity_label="ERROR",
                    warnings=[QualityWarning(issue="error", severity=1.0, message=str(e))],
                    reasons=[],
                    processing_time_ms=0,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ))

        total_time = (time.time() - total_start) * 1000

        # Compute summary
        authentic = sum(1 for p in predictions if p.risk_score < 0.3)
        suspicious = sum(1 for p in predictions if 0.3 <= p.risk_score < 0.7)
        counterfeit = sum(1 for p in predictions if p.risk_score >= 0.7)

        return BatchPredictionResponse(
            model_version=app.state.model_version,
            total_images=len(predictions),
            total_time_ms=round(total_time, 2),
            predictions=predictions,
            summary={
                "authentic": authentic,
                "suspicious": suspicious,
                "counterfeit": counterfeit,
                "avg_confidence": round(sum(p.confidence for p in predictions) / len(predictions), 4) if predictions else 0,
            },
        )

    return app


# Global app instance
app = create_app() if FASTAPI_AVAILABLE else None


# ---------------------------------------------------------------------------
# Server Management
# ---------------------------------------------------------------------------


def build_app(config_path: Path) -> Any:
    """Build and configure the FastAPI app.

    Args:
        config_path: Path to configuration YAML.

    Returns:
        Configured FastAPI app.
    """
    if not app:
        raise RuntimeError("FastAPI not available. Install: pip install -e '.[backend]'")

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(config_path)
    setup_logging(cfg)

    app.state.recognizer = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)
    app.state.model_version = cfg.get("model", {}).get("version", __version__)

    log.info(f"Recognizer loaded from {config_path}")
    log.info(f"Model version: {app.state.model_version}")

    return app


def run() -> None:
    """Entry point for running the server."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI not available. Install: pip install -e '.[backend]'")

    parser = argparse.ArgumentParser(description="Currency Guard API Server")
    parser.add_argument("--config", default="configs/demo.yaml", help="Config file path")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    import uvicorn

    repo_root = repo_root_from_file(__file__)
    config_path = (repo_root / args.config).resolve()
    build_app(config_path)

    print(f"\n🚀 Currency Guard API Server")
    print(f"   Version: {__version__}")
    print(f"   Config: {config_path}")
    print(f"   Docs: http://{args.host}:{args.port}/docs")
    print()

    uvicorn.run(
        "currency_guard.backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    run()
