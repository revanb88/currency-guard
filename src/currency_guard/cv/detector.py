"""Concrete NoteDetector implementations.

This module provides:
  - StubNoteDetector: Always returns the full frame as "detected" (for testing).
  - CenterCropDetector: Extracts center crop as detection.
  - ContourNoteDetector: Simple contour-based detection (largest rectangular region).
  - TODO: CNNNoteDetector: Real detection using object detection model.
"""

from __future__ import annotations

import numpy as np

from currency_guard.core.interfaces import NoteDetector
from currency_guard.core.schemas import BoundingBox, DetectionResult, FrameInput
from currency_guard.cv.preprocess import PreprocessSpec, preprocess_rgb01, rgb_to_gray


class StubNoteDetector(NoteDetector):
    """Stub detector that assumes the entire frame contains a currency note.

    This is a placeholder for development and testing. In production, replace
    with a real object detection model (YOLO, EfficientDet, etc.).

    The stub:
      - Returns the full frame as the detected region.
      - Applies basic preprocessing (resize, normalize).
      - Always returns detected=True with high confidence.
    """

    def __init__(self, preprocess_spec: PreprocessSpec | None = None):
        """Initialize the stub detector.

        Args:
            preprocess_spec: Preprocessing specification for output size.
        """
        self._spec = preprocess_spec or PreprocessSpec()

    def detect(self, frame: FrameInput) -> DetectionResult:
        """Detect currency note in the frame (stub: returns full frame).

        Args:
            frame: Raw camera frame input.

        Returns:
            DetectionResult with the full frame as detected region.
        """
        h, w = frame.rgb.shape[:2]

        # Stub: use full frame as bounding box
        bbox = BoundingBox(x=0, y=0, width=w, height=h, confidence=0.99)

        # Preprocess the cropped region
        cropped = preprocess_rgb01(frame.rgb, self._spec)

        return DetectionResult(
            detected=True,
            bbox=bbox,
            cropped_rgb=cropped,
            orientation_degrees=0,
            detection_confidence=0.99,
        )

    @property
    def name(self) -> str:
        return "StubNoteDetector"


class CenterCropDetector(NoteDetector):
    """Detector that extracts a center crop as the note region.

    Useful when the note is expected to be roughly centered in the frame.
    """

    def __init__(
        self,
        crop_ratio: float = 0.7,
        preprocess_spec: PreprocessSpec | None = None,
    ):
        """Initialize the center crop detector.

        Args:
            crop_ratio: Fraction of frame to keep (0.7 = 70% center crop).
            preprocess_spec: Preprocessing specification for output size.
        """
        self._crop_ratio = crop_ratio
        self._spec = preprocess_spec or PreprocessSpec()

    def detect(self, frame: FrameInput) -> DetectionResult:
        """Extract center crop as detected note region.

        Args:
            frame: Raw camera frame input.

        Returns:
            DetectionResult with center crop as detected region.
        """
        h, w = frame.rgb.shape[:2]

        # Calculate center crop
        crop_h = int(h * self._crop_ratio)
        crop_w = int(w * self._crop_ratio)
        y0 = (h - crop_h) // 2
        x0 = (w - crop_w) // 2

        bbox = BoundingBox(x=x0, y=y0, width=crop_w, height=crop_h, confidence=0.85)

        # Extract and preprocess
        cropped_raw = frame.rgb[y0 : y0 + crop_h, x0 : x0 + crop_w, :]
        cropped = preprocess_rgb01(cropped_raw, self._spec)

        return DetectionResult(
            detected=True,
            bbox=bbox,
            cropped_rgb=cropped,
            orientation_degrees=0,
            detection_confidence=0.85,
        )

    @property
    def name(self) -> str:
        return f"CenterCropDetector(ratio={self._crop_ratio})"


class ContourNoteDetector(NoteDetector):
    """Contour-based detector that finds the largest rectangular region.

    Uses edge detection and contour analysis to locate a currency note.
    This is a simple baseline that works reasonably well when:
      - The note has good contrast against the background.
      - The note is relatively flat (not heavily folded).
      - Only one note is visible in the frame.

    Algorithm:
      1. Convert to grayscale
      2. Apply Gaussian blur to reduce noise
      3. Canny edge detection
      4. Find contours
      5. Approximate contours to polygons
      6. Select the largest 4-sided polygon (likely the note)
    """

    def __init__(
        self,
        preprocess_spec: PreprocessSpec | None = None,
        min_area_ratio: float = 0.1,
        canny_low: float = 0.1,
        canny_high: float = 0.3,
        blur_sigma: float = 1.5,
    ):
        """Initialize the contour detector.

        Args:
            preprocess_spec: Preprocessing specification for output size.
            min_area_ratio: Minimum area as fraction of image (reject small detections).
            canny_low: Low threshold for Canny edge detection (relative to max).
            canny_high: High threshold for Canny edge detection (relative to max).
            blur_sigma: Gaussian blur sigma for noise reduction.
        """
        self._spec = preprocess_spec or PreprocessSpec()
        self._min_area_ratio = min_area_ratio
        self._canny_low = canny_low
        self._canny_high = canny_high
        self._blur_sigma = blur_sigma

    def detect(self, frame: FrameInput) -> DetectionResult:
        """Detect currency note using contour analysis.

        Args:
            frame: Raw camera frame input.

        Returns:
            DetectionResult with detected note bounding box.
        """
        h, w = frame.rgb.shape[:2]
        min_area = h * w * self._min_area_ratio

        # Convert to grayscale
        gray = rgb_to_gray(frame.rgb)

        # Apply Gaussian blur
        gray_blurred = _gaussian_blur(gray, sigma=self._blur_sigma)

        # Canny edge detection
        edges = _canny_edge_detect(
            gray_blurred,
            low_threshold=self._canny_low,
            high_threshold=self._canny_high,
        )

        # Find contours
        contours = _find_contours(edges)

        # Find the best quadrilateral contour
        best_bbox = None
        best_area = 0
        best_confidence = 0.0

        for contour in contours:
            # Approximate contour to polygon
            approx = _approximate_polygon(contour, epsilon_ratio=0.02)

            # We want quadrilaterals (4 vertices) - currency notes are rectangular
            if len(approx) == 4:
                area = _polygon_area(approx)
                if area > min_area and area > best_area:
                    bbox = _polygon_to_bbox(approx)
                    best_bbox = bbox
                    best_area = area
                    # Confidence based on how much of the image the detection covers
                    best_confidence = min(0.95, 0.5 + 0.5 * (area / (h * w)))

        # If no quadrilateral found, try largest contour bounding box
        if best_bbox is None and contours:
            largest = max(contours, key=lambda c: _contour_area(c))
            area = _contour_area(largest)
            if area > min_area:
                best_bbox = _contour_to_bbox(largest)
                best_area = area
                best_confidence = min(0.7, 0.3 + 0.4 * (area / (h * w)))

        # Fallback to center crop if nothing found
        if best_bbox is None:
            return DetectionResult(
                detected=False,
                bbox=None,
                cropped_rgb=None,
                orientation_degrees=0,
                detection_confidence=0.0,
            )

        # Clamp bbox to image bounds
        x0 = max(0, best_bbox.x)
        y0 = max(0, best_bbox.y)
        x1 = min(w, best_bbox.x + best_bbox.width)
        y1 = min(h, best_bbox.y + best_bbox.height)

        clamped_bbox = BoundingBox(
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            confidence=best_confidence,
        )

        # Extract and preprocess cropped region
        cropped_raw = frame.rgb[y0:y1, x0:x1, :]
        cropped = preprocess_rgb01(cropped_raw, self._spec)

        return DetectionResult(
            detected=True,
            bbox=clamped_bbox,
            cropped_rgb=cropped,
            orientation_degrees=0,
            detection_confidence=best_confidence,
        )

    @property
    def name(self) -> str:
        return "ContourNoteDetector"


# ---------------------------------------------------------------------------
# Helper functions for contour detection (pure numpy, no OpenCV dependency)
# ---------------------------------------------------------------------------


def _gaussian_blur(gray: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Apply Gaussian blur using separable convolution."""
    size = int(4 * sigma + 1) | 1  # Ensure odd
    x = np.arange(size) - size // 2
    kernel = np.exp(-x**2 / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    # Separable convolution
    blurred = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, gray)
    blurred = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, blurred)
    return blurred.astype(np.float32)


def _canny_edge_detect(
    gray: np.ndarray,
    low_threshold: float = 0.1,
    high_threshold: float = 0.3,
) -> np.ndarray:
    """Simple Canny-like edge detection.

    Simplified implementation without non-maximum suppression or hysteresis.
    For production, use OpenCV's Canny.
    """
    # Sobel gradients
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    gx = _convolve2d(gray, sobel_x)
    gy = _convolve2d(gray, sobel_y)

    # Gradient magnitude
    magnitude = np.sqrt(gx**2 + gy**2)

    # Normalize and threshold
    mag_max = magnitude.max() + 1e-8
    magnitude = magnitude / mag_max

    # Double threshold
    edges = np.zeros_like(magnitude, dtype=np.float32)
    edges[magnitude > high_threshold] = 1.0
    edges[(magnitude > low_threshold) & (magnitude <= high_threshold)] = 0.5

    # Simple hysteresis: expand strong edges to weak neighbors
    result = edges.copy()
    for _ in range(3):  # Iterate a few times
        dilated = _dilate(result > 0.5)
        result[(edges > 0.3) & dilated] = 1.0

    return (result > 0.5).astype(np.float32)


def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Simple 2D convolution."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    # Pad image
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="edge")

    # Convolve
    h, w = image.shape
    result = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            result += kernel[i, j] * padded[i : i + h, j : j + w]

    return result


def _dilate(binary: np.ndarray) -> np.ndarray:
    """Simple binary dilation with 3x3 kernel."""
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    result = np.zeros_like(binary)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            result |= padded[1 + di : -1 + di or None, 1 + dj : -1 + dj or None]
    return result


def _find_contours(edges: np.ndarray) -> list[np.ndarray]:
    """Find contours in binary edge image.

    Simplified contour finding using connected components and boundary tracing.
    Returns list of contours, each as Nx2 array of (x, y) coordinates.
    """
    h, w = edges.shape
    binary = (edges > 0.5).astype(np.uint8)
    visited = np.zeros_like(binary, dtype=bool)
    contours: list[np.ndarray] = []

    # Find boundary pixels
    # A boundary pixel is on the edge and has at least one non-edge neighbor
    boundary = binary.copy()
    interior = _erode(binary)
    boundary = boundary & ~interior

    # Trace contours by following boundary pixels
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if boundary[y, x] and not visited[y, x]:
                contour = _trace_contour(boundary, visited, x, y)
                if len(contour) > 10:  # Minimum contour length
                    contours.append(np.array(contour))

    return contours


def _erode(binary: np.ndarray) -> np.ndarray:
    """Simple binary erosion with 3x3 kernel."""
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    result = np.ones_like(binary, dtype=np.uint8)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            result &= padded[1 + di : -1 + di or None, 1 + dj : -1 + dj or None]
    return result


def _trace_contour(
    boundary: np.ndarray,
    visited: np.ndarray,
    start_x: int,
    start_y: int,
) -> list[tuple[int, int]]:
    """Trace a contour starting from a point."""
    h, w = boundary.shape
    contour: list[tuple[int, int]] = []
    x, y = start_x, start_y

    # 8-connected neighbors in order (for consistent tracing)
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

    for _ in range(10000):  # Max iterations to prevent infinite loops
        if visited[y, x]:
            break
        visited[y, x] = True
        contour.append((x, y))

        # Find next boundary pixel
        found = False
        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                if boundary[ny, nx] and not visited[ny, nx]:
                    x, y = nx, ny
                    found = True
                    break

        if not found:
            break

    return contour


def _approximate_polygon(contour: np.ndarray, epsilon_ratio: float = 0.02) -> np.ndarray:
    """Approximate contour with fewer vertices (Douglas-Peucker algorithm)."""
    if len(contour) < 3:
        return contour

    # Calculate epsilon based on contour perimeter
    perimeter = _contour_perimeter(contour)
    epsilon = epsilon_ratio * perimeter

    return _douglas_peucker(contour, epsilon)


def _douglas_peucker(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Douglas-Peucker polygon simplification."""
    if len(points) <= 2:
        return points

    # Find the point with maximum distance from line between first and last
    start, end = points[0], points[-1]
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-8:
        return np.array([start, end])

    line_unit = line_vec / line_len

    # Perpendicular distances
    max_dist = 0.0
    max_idx = 0
    for i in range(1, len(points) - 1):
        point_vec = points[i] - start
        proj_len = np.dot(point_vec, line_unit)
        proj = start + proj_len * line_unit
        dist = np.linalg.norm(points[i] - proj)
        if dist > max_dist:
            max_dist = dist
            max_idx = i

    if max_dist > epsilon:
        # Recursive simplification
        left = _douglas_peucker(points[: max_idx + 1], epsilon)
        right = _douglas_peucker(points[max_idx:], epsilon)
        return np.vstack([left[:-1], right])
    else:
        return np.array([start, end])


def _contour_perimeter(contour: np.ndarray) -> float:
    """Calculate contour perimeter."""
    if len(contour) < 2:
        return 0.0
    shifted = np.roll(contour, -1, axis=0)
    return float(np.sum(np.linalg.norm(contour - shifted, axis=1)))


def _polygon_area(polygon: np.ndarray) -> float:
    """Calculate polygon area using shoelace formula."""
    n = len(polygon)
    if n < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_to_bbox(polygon: np.ndarray) -> BoundingBox:
    """Convert polygon to axis-aligned bounding box."""
    x_min = int(polygon[:, 0].min())
    x_max = int(polygon[:, 0].max())
    y_min = int(polygon[:, 1].min())
    y_max = int(polygon[:, 1].max())
    return BoundingBox(
        x=x_min,
        y=y_min,
        width=x_max - x_min,
        height=y_max - y_min,
    )


def _contour_area(contour: np.ndarray) -> float:
    """Calculate contour area."""
    return _polygon_area(contour)


def _contour_to_bbox(contour: np.ndarray) -> BoundingBox:
    """Convert contour to bounding box."""
    return _polygon_to_bbox(contour)
