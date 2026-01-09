"""Batch inference utilities for demo applications.

Provides:
  - Folder inference with progress tracking
  - Video inference with frame sampling
  - JSON result output
  - Annotated image generation
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import numpy as np

from currency_guard.version import __version__

log = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Single inference result.

    Attributes:
        filename: Source file name.
        denomination: Predicted denomination.
        confidence: Classification confidence [0, 1].
        risk_score: Counterfeit risk score [0, 1].
        is_authentic: True if risk_score < threshold.
        warnings: Quality warnings.
        reasons: Counterfeit reasons.
        processing_time_ms: Processing time in milliseconds.
        bbox: Detected bounding box (x1, y1, x2, y2) or None.
    """

    filename: str
    denomination: int
    confidence: float
    risk_score: float
    is_authentic: bool = True
    warnings: list[dict] = field(default_factory=list)
    reasons: list[dict] = field(default_factory=list)
    processing_time_ms: float = 0.0
    bbox: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        d = asdict(self)
        d["confidence"] = round(d["confidence"], 4)
        d["risk_score"] = round(d["risk_score"], 4)
        d["processing_time_ms"] = round(d["processing_time_ms"], 2)
        return d


@dataclass
class BatchResults:
    """Results from batch inference.

    Attributes:
        results: List of individual results.
        model_version: Model version string.
        timestamp: Inference timestamp.
        total_time_seconds: Total processing time.
        images_per_second: Processing throughput.
    """

    results: list[InferenceResult]
    model_version: str = __version__
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_time_seconds: float = 0.0
    images_per_second: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "model_version": self.model_version,
            "timestamp": self.timestamp,
            "total_time_seconds": round(self.total_time_seconds, 2),
            "images_per_second": round(self.images_per_second, 2),
            "total_images": len(self.results),
            "summary": self._summary(),
            "results": [r.to_dict() for r in self.results],
        }

    def _summary(self) -> dict:
        """Generate summary statistics."""
        if not self.results:
            return {}

        authentic = sum(1 for r in self.results if r.risk_score < 0.3)
        suspicious = sum(1 for r in self.results if 0.3 <= r.risk_score < 0.7)
        counterfeit = sum(1 for r in self.results if r.risk_score >= 0.7)

        risk_scores = [r.risk_score for r in self.results]
        confidences = [r.confidence for r in self.results]

        return {
            "authentic": authentic,
            "suspicious": suspicious,
            "counterfeit": counterfeit,
            "avg_confidence": round(sum(confidences) / len(confidences), 4),
            "avg_risk_score": round(sum(risk_scores) / len(risk_scores), 4),
            "min_confidence": round(min(confidences), 4),
            "max_risk_score": round(max(risk_scores), 4),
        }

    def to_json(self, path: Path, indent: int = 2) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)
        log.info(f"Results saved to {path}")


def run_folder_inference(
    folder_path: Path,
    recognizer: Any,
    output_dir: Path | None = None,
    save_annotated: bool = False,
    risk_threshold: float = 0.3,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp"),
    progress_callback: Any | None = None,
) -> BatchResults:
    """Run inference on all images in a folder.

    Args:
        folder_path: Path to folder containing images.
        recognizer: CurrencyRecognizer instance.
        output_dir: Optional output directory for annotated images.
        save_annotated: Whether to save annotated images.
        risk_threshold: Threshold for authentic classification.
        extensions: Image file extensions to process.
        progress_callback: Optional callback(current, total, filename).

    Returns:
        BatchResults with all inference results.
    """
    from currency_guard.data.dataset import load_rgb

    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    # Find all image files
    image_files = []
    for ext in extensions:
        image_files.extend(folder_path.glob(f"*{ext}"))
        image_files.extend(folder_path.glob(f"*{ext.upper()}"))

    image_files = sorted(set(image_files))
    log.info(f"Found {len(image_files)} images in {folder_path}")

    if not image_files:
        return BatchResults(results=[])

    # Setup output directory
    if save_annotated and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Process images
    results: list[InferenceResult] = []
    start_time = time.time()

    for i, image_path in enumerate(image_files):
        if progress_callback:
            progress_callback(i + 1, len(image_files), image_path.name)

        try:
            # Load image
            img = load_rgb(image_path)

            # Run inference
            img_start = time.time()
            pred = recognizer.predict_rgb01(img)
            img_time_ms = (time.time() - img_start) * 1000

            # Create result
            result = InferenceResult(
                filename=image_path.name,
                denomination=pred.denomination,
                confidence=pred.denomination_confidence,
                risk_score=pred.counterfeit_risk,
                is_authentic=pred.counterfeit_risk < risk_threshold,
                processing_time_ms=img_time_ms,
            )
            results.append(result)

            # Save annotated image
            if save_annotated and output_dir:
                _save_annotated(
                    img, result, output_dir / f"annotated_{image_path.name}"
                )

        except Exception as e:
            log.warning(f"Error processing {image_path.name}: {e}")
            results.append(InferenceResult(
                filename=image_path.name,
                denomination=0,
                confidence=0.0,
                risk_score=1.0,
                is_authentic=False,
            ))

    total_time = time.time() - start_time

    return BatchResults(
        results=results,
        total_time_seconds=total_time,
        images_per_second=len(results) / total_time if total_time > 0 else 0,
    )


def run_video_inference(
    video_path: Path,
    recognizer: Any,
    output_dir: Path | None = None,
    save_annotated: bool = False,
    frame_interval: int = 10,
    max_frames: int = 100,
    risk_threshold: float = 0.3,
    progress_callback: Any | None = None,
) -> BatchResults:
    """Run inference on video file.

    Args:
        video_path: Path to video file.
        recognizer: CurrencyRecognizer instance.
        output_dir: Optional output directory for annotated frames.
        save_annotated: Whether to save annotated frames.
        frame_interval: Process every Nth frame.
        max_frames: Maximum frames to process.
        risk_threshold: Threshold for authentic classification.
        progress_callback: Optional callback(current, total, filename).

    Returns:
        BatchResults with inference results for sampled frames.
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV required for video processing. Install: pip install opencv-python")

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames_to_process = min(max_frames, total_frames // frame_interval)

    log.info(f"Video: {video_path.name}, {total_frames} frames @ {fps:.1f} FPS")
    log.info(f"Processing {frames_to_process} frames (interval: {frame_interval})")

    # Setup output directory
    if save_annotated and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Process frames
    results: list[InferenceResult] = []
    start_time = time.time()
    frame_idx = 0
    processed = 0

    while processed < max_frames:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames according to interval
        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        if progress_callback:
            progress_callback(processed + 1, frames_to_process, f"frame_{frame_idx:06d}")

        try:
            # Convert BGR to RGB and normalize
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = rgb.astype(np.float32) / 255.0

            # Run inference
            img_start = time.time()
            pred = recognizer.predict_rgb01(img)
            img_time_ms = (time.time() - img_start) * 1000

            # Create result
            result = InferenceResult(
                filename=f"frame_{frame_idx:06d}.jpg",
                denomination=pred.denomination,
                confidence=pred.denomination_confidence,
                risk_score=pred.counterfeit_risk,
                is_authentic=pred.counterfeit_risk < risk_threshold,
                processing_time_ms=img_time_ms,
            )
            results.append(result)

            # Save annotated frame
            if save_annotated and output_dir:
                _save_annotated(
                    img, result, output_dir / f"frame_{frame_idx:06d}.jpg"
                )

        except Exception as e:
            log.warning(f"Error processing frame {frame_idx}: {e}")

        frame_idx += 1
        processed += 1

    cap.release()
    total_time = time.time() - start_time

    return BatchResults(
        results=results,
        total_time_seconds=total_time,
        images_per_second=len(results) / total_time if total_time > 0 else 0,
    )


def _save_annotated(
    image: np.ndarray,
    result: InferenceResult,
    output_path: Path,
) -> None:
    """Save annotated image."""
    try:
        from currency_guard.demo.annotate import annotate_image

        annotate_image(
            image=image,
            denomination=result.denomination,
            confidence=result.confidence,
            risk_score=result.risk_score,
            bbox=result.bbox,
            output_path=output_path,
        )
    except ImportError:
        log.warning("PIL not available, skipping annotation")
    except Exception as e:
        log.warning(f"Error annotating image: {e}")


def stream_inference(
    image_paths: list[Path],
    recognizer: Any,
) -> Generator[InferenceResult, None, None]:
    """Stream inference results one at a time.

    Args:
        image_paths: List of image paths.
        recognizer: CurrencyRecognizer instance.

    Yields:
        InferenceResult for each image.
    """
    from currency_guard.data.dataset import load_rgb

    for image_path in image_paths:
        try:
            img = load_rgb(image_path)
            start_time = time.time()
            pred = recognizer.predict_rgb01(img)
            processing_time = (time.time() - start_time) * 1000

            yield InferenceResult(
                filename=image_path.name,
                denomination=pred.denomination,
                confidence=pred.denomination_confidence,
                risk_score=pred.counterfeit_risk,
                is_authentic=pred.counterfeit_risk < 0.3,
                processing_time_ms=processing_time,
            )
        except Exception as e:
            log.warning(f"Error processing {image_path}: {e}")
            yield InferenceResult(
                filename=image_path.name,
                denomination=0,
                confidence=0.0,
                risk_score=1.0,
                is_authentic=False,
            )
