"""Computer vision preprocessing pipeline.

Exports:
  - NoteDetector implementations: StubNoteDetector, CenterCropDetector, ContourNoteDetector
  - QualityGate implementations: BasicQualityGate, StubQualityGate, StrictQualityGate
  - Preprocessing utilities: preprocess_rgb01, PreprocessSpec, and individual functions
"""

from currency_guard.cv.detector import CenterCropDetector, ContourNoteDetector, StubNoteDetector
from currency_guard.cv.preprocess import (
    PreprocessSpec,
    align_orientation,
    compute_sharpness_score,
    correct_perspective,
    crop_roi,
    crop_roi_from_bbox,
    flip_horizontal,
    flip_vertical,
    normalize_illumination,
    preprocess_frame_sequence,
    preprocess_rgb01,
    resize_image,
    rgb_to_gray,
    rotate_90,
    select_best_frame,
)
from currency_guard.cv.quality import BasicQualityGate, StrictQualityGate, StubQualityGate

__all__ = [
    # Detectors
    "StubNoteDetector",
    "CenterCropDetector",
    "ContourNoteDetector",
    # Quality gates
    "BasicQualityGate",
    "StubQualityGate",
    "StrictQualityGate",
    # Preprocessing config
    "PreprocessSpec",
    # Full pipelines
    "preprocess_rgb01",
    "preprocess_frame_sequence",
    # Best-frame selection
    "compute_sharpness_score",
    "select_best_frame",
    # Illumination
    "normalize_illumination",
    # Perspective/alignment (stubs)
    "correct_perspective",
    "align_orientation",
    "rotate_90",
    "flip_horizontal",
    "flip_vertical",
    # ROI cropping
    "crop_roi",
    "crop_roi_from_bbox",
    # Resize
    "resize_image",
    # Color conversion
    "rgb_to_gray",
]

