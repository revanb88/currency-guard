#!/usr/bin/env python
"""CLI demo for currency recognition and counterfeit detection.

Usage:
    # Single image
    python scripts/demo_cli.py image --input data/synth/images/denom_10/auth_00001.png

    # Folder batch processing
    python scripts/demo_cli.py folder --input data/synth/images/denom_100 --output results/

    # Video processing
    python scripts/demo_cli.py video --input video.mp4 --output results/

Features:
  - JSON output with all predictions
  - Annotated images with bounding boxes and labels
  - Rich console output with color-coded results
  - Progress tracking for batch processing
  - Model version in all outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Add src to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from currency_guard.config import load_config
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.version import __version__

log = logging.getLogger(__name__)


def cmd_image(args: argparse.Namespace) -> int:
    """Process a single image."""
    from currency_guard.demo.console_ui import ConsoleUI
    from currency_guard.demo.inference import InferenceResult
    from currency_guard.data.dataset import load_rgb

    ui = ConsoleUI(use_color=not args.no_color, model_version=__version__)
    ui.header("Currency Recognition - Single Image")

    # Load config and model
    cfg = load_config(args.config)
    recognizer = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)
    ui.success(f"Model loaded: {args.config.name}")

    # Load and process image
    image_path = Path(args.input)
    if not image_path.is_absolute():
        image_path = repo_root / image_path

    if not image_path.exists():
        ui.error(f"Image not found: {image_path}")
        return 1

    ui.info(f"Processing: {image_path.name}")

    try:
        img = load_rgb(image_path)
        start_time = time.time()
        pred = recognizer.predict_rgb01(img)
        processing_time = (time.time() - start_time) * 1000

        result = InferenceResult(
            filename=image_path.name,
            denomination=pred.denomination,
            confidence=pred.denomination_confidence,
            risk_score=pred.counterfeit_risk,
            is_authentic=pred.counterfeit_risk < args.threshold,
            processing_time_ms=processing_time,
        )

        # Print result
        ui.print_prediction(
            filename=result.filename,
            denomination=result.denomination,
            confidence=result.confidence,
            risk_score=result.risk_score,
        )

        # Save JSON output
        if args.output:
            output_path = Path(args.output)
            if output_path.is_dir():
                output_path = output_path / f"{image_path.stem}_result.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            output_data = {
                "model_version": __version__,
                "result": result.to_dict(),
            }
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=2)
            ui.success(f"Result saved to: {output_path}")

        # Save annotated image
        if args.annotate:
            try:
                from currency_guard.demo.annotate import annotate_image

                annotate_path = Path(args.annotate)
                if annotate_path.is_dir():
                    annotate_path = annotate_path / f"annotated_{image_path.name}"

                annotate_image(
                    image=img,
                    denomination=result.denomination,
                    confidence=result.confidence,
                    risk_score=result.risk_score,
                    output_path=annotate_path,
                )
                ui.success(f"Annotated image saved to: {annotate_path}")
            except ImportError:
                ui.warning("PIL not available, skipping annotation")

        print(f"\n  Processing time: {processing_time:.1f}ms")

    except Exception as e:
        ui.error(f"Processing failed: {e}")
        return 1

    return 0


def cmd_folder(args: argparse.Namespace) -> int:
    """Process all images in a folder."""
    from currency_guard.demo.console_ui import ConsoleUI
    from currency_guard.demo.inference import run_folder_inference

    ui = ConsoleUI(use_color=not args.no_color, model_version=__version__)
    ui.header("Currency Recognition - Folder Batch")

    # Load config and model
    cfg = load_config(args.config)
    recognizer = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)
    ui.success(f"Model loaded: {args.config.name}")

    # Setup paths
    folder_path = Path(args.input)
    if not folder_path.is_absolute():
        folder_path = repo_root / folder_path

    if not folder_path.exists():
        ui.error(f"Folder not found: {folder_path}")
        return 1

    output_dir = Path(args.output) if args.output else None

    # Run batch inference
    ui.info(f"Processing folder: {folder_path}")

    def progress_callback(current: int, total: int, filename: str) -> None:
        if not args.quiet:
            ui.progress(current, total, filename)

    try:
        results = run_folder_inference(
            folder_path=folder_path,
            recognizer=recognizer,
            output_dir=output_dir / "annotated" if output_dir and args.annotate else None,
            save_annotated=args.annotate,
            risk_threshold=args.threshold,
            progress_callback=progress_callback,
        )

        # Print individual results (if not quiet)
        if not args.quiet:
            ui.subheader("Results")
            for result in results.results:
                ui.print_prediction(
                    filename=result.filename,
                    denomination=result.denomination,
                    confidence=result.confidence,
                    risk_score=result.risk_score,
                    warnings=result.warnings,
                    reasons=result.reasons,
                )

        # Print summary
        summary = results.to_dict()["summary"]
        ui.print_summary(
            total=len(results.results),
            authentic=summary.get("authentic", 0),
            suspicious=summary.get("suspicious", 0),
            counterfeit=summary.get("counterfeit", 0),
            processing_time=results.total_time_seconds,
        )

        # Save JSON output
        if output_dir:
            json_path = output_dir / "results.json"
            results.to_json(json_path)
            ui.success(f"Results saved to: {json_path}")

    except Exception as e:
        ui.error(f"Processing failed: {e}")
        return 1

    return 0


def cmd_video(args: argparse.Namespace) -> int:
    """Process a video file."""
    from currency_guard.demo.console_ui import ConsoleUI
    from currency_guard.demo.inference import run_video_inference

    ui = ConsoleUI(use_color=not args.no_color, model_version=__version__)
    ui.header("Currency Recognition - Video")

    # Load config and model
    cfg = load_config(args.config)
    recognizer = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)
    ui.success(f"Model loaded: {args.config.name}")

    # Setup paths
    video_path = Path(args.input)
    if not video_path.is_absolute():
        video_path = repo_root / video_path

    if not video_path.exists():
        ui.error(f"Video not found: {video_path}")
        return 1

    output_dir = Path(args.output) if args.output else None

    # Run video inference
    ui.info(f"Processing video: {video_path.name}")

    def progress_callback(current: int, total: int, filename: str) -> None:
        if not args.quiet:
            ui.progress(current, total, filename)

    try:
        results = run_video_inference(
            video_path=video_path,
            recognizer=recognizer,
            output_dir=output_dir / "frames" if output_dir and args.annotate else None,
            save_annotated=args.annotate,
            frame_interval=args.frame_interval,
            max_frames=args.max_frames,
            risk_threshold=args.threshold,
            progress_callback=progress_callback,
        )

        # Print summary
        summary = results.to_dict()["summary"]
        ui.print_summary(
            total=len(results.results),
            authentic=summary.get("authentic", 0),
            suspicious=summary.get("suspicious", 0),
            counterfeit=summary.get("counterfeit", 0),
            processing_time=results.total_time_seconds,
        )

        # Save JSON output
        if output_dir:
            json_path = output_dir / "video_results.json"
            results.to_json(json_path)
            ui.success(f"Results saved to: {json_path}")

    except ImportError as e:
        ui.error(f"Missing dependency: {e}")
        ui.info("Install OpenCV: pip install opencv-python")
        return 1
    except Exception as e:
        ui.error(f"Processing failed: {e}")
        return 1

    return 0


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Currency Recognition Demo CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image
  python scripts/demo_cli.py image --input image.png

  # Folder batch processing
  python scripts/demo_cli.py folder --input data/synth/images/denom_100 --output results/

  # Video processing
  python scripts/demo_cli.py video --input video.mp4 --output results/ --frame-interval 30
        """,
    )
    parser.add_argument("--version", action="version", version=f"currency-guard {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Common arguments
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs" / "demo.yaml",
        help="Path to config YAML",
    )
    common.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output directory for results",
    )
    common.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Risk threshold for authentic classification (default: 0.3)",
    )
    common.add_argument(
        "--annotate",
        action="store_true",
        help="Save annotated images",
    )
    common.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored console output",
    )
    common.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Minimal output (only summary)",
    )
    common.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging",
    )

    # Image command
    image_parser = subparsers.add_parser(
        "image",
        parents=[common],
        help="Process a single image",
    )
    image_parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input image path",
    )

    # Folder command
    folder_parser = subparsers.add_parser(
        "folder",
        parents=[common],
        help="Process all images in a folder",
    )
    folder_parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input folder path",
    )

    # Video command
    video_parser = subparsers.add_parser(
        "video",
        parents=[common],
        help="Process a video file",
    )
    video_parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input video path",
    )
    video_parser.add_argument(
        "--frame-interval",
        type=int,
        default=10,
        help="Process every Nth frame (default: 10)",
    )
    video_parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum frames to process (default: 100)",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging({"logging": {"level": log_level}})

    # Dispatch to command handler
    if args.command == "image":
        return cmd_image(args)
    elif args.command == "folder":
        return cmd_folder(args)
    elif args.command == "video":
        return cmd_video(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
