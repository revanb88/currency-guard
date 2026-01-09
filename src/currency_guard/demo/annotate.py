"""Image annotation utilities for demo output.

Provides:
  - Bounding box drawing
  - Label overlay
  - Risk score visualization
  - Warning indicators
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Try to import PIL for image manipulation
try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None  # type: ignore[assignment, misc]
    ImageDraw = None  # type: ignore[assignment, misc]
    ImageFont = None  # type: ignore[assignment, misc]


@dataclass
class AnnotationConfig:
    """Configuration for image annotation.

    Attributes:
        font_size: Font size for labels.
        line_width: Bounding box line width.
        authentic_color: Color for authentic notes (RGB).
        suspicious_color: Color for suspicious notes (RGB).
        counterfeit_color: Color for counterfeit notes (RGB).
        warning_color: Color for quality warnings (RGB).
        show_confidence: Whether to show confidence percentage.
        show_risk: Whether to show risk score.
        show_warnings: Whether to show warning indicators.
    """

    font_size: int = 16
    line_width: int = 3
    authentic_color: tuple[int, int, int] = (0, 200, 0)  # Green
    suspicious_color: tuple[int, int, int] = (255, 200, 0)  # Yellow
    counterfeit_color: tuple[int, int, int] = (255, 0, 0)  # Red
    warning_color: tuple[int, int, int] = (255, 165, 0)  # Orange
    show_confidence: bool = True
    show_risk: bool = True
    show_warnings: bool = True


class ImageAnnotator:
    """Annotate images with prediction results.

    Example:
        annotator = ImageAnnotator()
        annotated = annotator.annotate(
            image=rgb_array,
            denomination=100,
            confidence=0.95,
            risk_score=0.02,
            bbox=(10, 20, 200, 150),
        )
        annotator.save(annotated, "output.png")
    """

    def __init__(self, config: AnnotationConfig | None = None):
        """Initialize annotator.

        Args:
            config: Annotation configuration.
        """
        if not PIL_AVAILABLE:
            raise ImportError("PIL required for image annotation. Install: pip install Pillow")

        self.config = config or AnnotationConfig()
        self._font = self._load_font()

    def _load_font(self) -> Any:
        """Load font for text rendering."""
        try:
            # Try to load a system font
            return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", self.config.font_size)
        except (OSError, AttributeError):
            try:
                return ImageFont.truetype("arial.ttf", self.config.font_size)
            except (OSError, AttributeError):
                # Fall back to default font
                return ImageFont.load_default()

    def _get_color(self, risk_score: float) -> tuple[int, int, int]:
        """Get color based on risk score."""
        if risk_score < 0.3:
            return self.config.authentic_color
        elif risk_score < 0.7:
            return self.config.suspicious_color
        else:
            return self.config.counterfeit_color

    def annotate(
        self,
        image: np.ndarray | Any,
        denomination: int,
        confidence: float,
        risk_score: float,
        bbox: tuple[int, int, int, int] | None = None,
        warnings: list[dict] | None = None,
        reasons: list[dict] | None = None,
    ) -> Any:
        """Annotate image with prediction results.

        Args:
            image: Input image (numpy array HWC or PIL Image).
            denomination: Predicted denomination.
            confidence: Classification confidence [0, 1].
            risk_score: Counterfeit risk score [0, 1].
            bbox: Bounding box (x1, y1, x2, y2) or None for full image.
            warnings: Quality warnings.
            reasons: Counterfeit reasons.

        Returns:
            Annotated PIL Image.
        """
        # Convert to PIL Image
        if isinstance(image, np.ndarray):
            if image.dtype == np.float32 or image.dtype == np.float64:
                image = (image * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)
        else:
            pil_image = image.copy()

        draw = ImageDraw.Draw(pil_image)
        color = self._get_color(risk_score)
        width, height = pil_image.size

        # Draw bounding box if provided
        if bbox:
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=self.config.line_width)

        # Prepare label text
        label_parts = [f"₹{denomination}"]
        if self.config.show_confidence:
            label_parts.append(f"{confidence:.0%}")
        if self.config.show_risk:
            if risk_score < 0.3:
                label_parts.append("✓")
            elif risk_score < 0.7:
                label_parts.append(f"?{risk_score:.0%}")
            else:
                label_parts.append(f"✗{risk_score:.0%}")

        label = " ".join(label_parts)

        # Calculate label position
        if bbox:
            label_x, label_y = bbox[0], bbox[1] - 25
        else:
            label_x, label_y = 10, 10

        # Ensure label is within image bounds
        label_y = max(5, label_y)

        # Draw label background
        try:
            label_bbox = draw.textbbox((label_x, label_y), label, font=self._font)
            padding = 4
            draw.rectangle(
                [
                    label_bbox[0] - padding,
                    label_bbox[1] - padding,
                    label_bbox[2] + padding,
                    label_bbox[3] + padding,
                ],
                fill=color,
            )
        except AttributeError:
            # Older PIL versions don't have textbbox
            pass

        # Draw label text
        text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
        draw.text((label_x, label_y), label, fill=text_color, font=self._font)

        # Draw warning indicators
        if warnings and self.config.show_warnings:
            warning_y = height - 30
            for i, w in enumerate(warnings[:3]):  # Max 3 warnings
                severity = w.get("severity", 0.5)
                issue = w.get("issue", "?")[:10]
                warning_color = self.config.warning_color if severity > 0.5 else (200, 200, 0)
                draw.text((10 + i * 80, warning_y), f"⚠{issue}", fill=warning_color, font=self._font)

        return pil_image

    def save(self, image: Any, path: Path | str) -> None:
        """Save annotated image.

        Args:
            image: PIL Image to save.
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        log.debug(f"Saved annotated image to {path}")


def annotate_image(
    image: np.ndarray,
    denomination: int,
    confidence: float,
    risk_score: float,
    bbox: tuple[int, int, int, int] | None = None,
    output_path: Path | str | None = None,
    config: AnnotationConfig | None = None,
) -> Any:
    """Convenience function to annotate a single image.

    Args:
        image: Input image (numpy array HWC, float32 [0,1] or uint8 [0,255]).
        denomination: Predicted denomination.
        confidence: Classification confidence.
        risk_score: Counterfeit risk score.
        bbox: Optional bounding box.
        output_path: Optional path to save annotated image.
        config: Annotation configuration.

    Returns:
        Annotated PIL Image.
    """
    annotator = ImageAnnotator(config)
    result = annotator.annotate(
        image=image,
        denomination=denomination,
        confidence=confidence,
        risk_score=risk_score,
        bbox=bbox,
    )

    if output_path:
        annotator.save(result, output_path)

    return result
