"""Demo application utilities.

Exports:
  - ConsoleUI: Rich console output with warnings and reasons
  - ImageAnnotator: Annotate images with predictions
  - run_folder_inference: Batch inference on image folder
  - run_video_inference: Inference on video file
"""

from currency_guard.demo.console_ui import ConsoleUI, print_prediction
from currency_guard.demo.annotate import ImageAnnotator, annotate_image
from currency_guard.demo.inference import (
    run_folder_inference,
    run_video_inference,
    InferenceResult,
)

__all__ = [
    "ConsoleUI",
    "print_prediction",
    "ImageAnnotator",
    "annotate_image",
    "run_folder_inference",
    "run_video_inference",
    "InferenceResult",
]
