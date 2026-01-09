"""CV preprocessing pipeline for currency note images.

This module provides the complete preprocessing pipeline:
  - Best-frame selection (sharpness scoring via variance of Laplacian)
  - Illumination normalization (histogram equalization, white balance)
  - Perspective correction (stub with TODO hooks)
  - Note alignment / orientation normalization (stub with TODO hooks)
  - ROI cropping from detector bounding box
  - Resize to canonical size

All functions work on RGB float32 arrays in [0, 1] range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreprocessSpec:
    """Preprocessing specification for inference consistency.

    Attributes:
        out_size: Output (width, height) in pixels.
        normalize_illumination: Whether to apply illumination normalization.
        apply_perspective_correction: Whether to apply perspective correction.
        apply_alignment: Whether to apply orientation alignment.
    """

    out_size: tuple[int, int] = (128, 64)  # (W, H)
    normalize_illumination: bool = True
    apply_perspective_correction: bool = False  # Stub - not yet implemented
    apply_alignment: bool = False  # Stub - not yet implemented


# ---------------------------------------------------------------------------
# Best-Frame Selection
# ---------------------------------------------------------------------------


def compute_sharpness_score(image: np.ndarray) -> float:
    """Compute sharpness score using variance of Laplacian.

    Higher score = sharper image. This is the standard focus measure
    used in autofocus algorithms.

    Args:
        image: RGB or grayscale image, float32 [0, 1] or uint8 [0, 255].

    Returns:
        Sharpness score (variance of Laplacian). Typical range:
          - Very blurry: < 0.001
          - Slightly blurry: 0.001 - 0.005
          - Acceptable: 0.005 - 0.02
          - Sharp: > 0.02
    """
    # Convert to grayscale if RGB
    if image.ndim == 3:
        gray = rgb_to_gray(image)
    else:
        gray = image

    # Normalize to [0, 1] if uint8
    if gray.dtype == np.uint8:
        gray = gray.astype(np.float32) / 255.0

    # Compute Laplacian using 3x3 kernel approximation
    # Laplacian kernel: [1, -2, 1] in both directions
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0

    laplacian = (
        gray[:-2, 1:-1]  # top
        + gray[2:, 1:-1]  # bottom
        + gray[1:-1, :-2]  # left
        + gray[1:-1, 2:]  # right
        - 4 * gray[1:-1, 1:-1]  # center
    )

    return float(np.var(laplacian))


def select_best_frame(
    frames: Sequence[np.ndarray],
    min_sharpness: float = 0.001,
) -> tuple[int, np.ndarray, float]:
    """Select the sharpest frame from a sequence.

    Useful for video streams where multiple frames are captured and
    the sharpest one should be used for inference.

    Args:
        frames: Sequence of RGB images, each (H, W, 3) float32 [0, 1].
        min_sharpness: Minimum acceptable sharpness score.

    Returns:
        Tuple of (best_index, best_frame, sharpness_score).
        Returns (0, frames[0], 0.0) if frames is empty or all below threshold.

    Example:
        >>> frames = [frame1, frame2, frame3]  # Video frames
        >>> idx, best, score = select_best_frame(frames)
        >>> print(f"Selected frame {idx} with sharpness {score:.4f}")
    """
    if len(frames) == 0:
        raise ValueError("frames sequence cannot be empty")

    best_idx = 0
    best_score = -1.0
    best_frame = frames[0]

    for i, frame in enumerate(frames):
        score = compute_sharpness_score(frame)
        if score > best_score:
            best_score = score
            best_idx = i
            best_frame = frame

    # Warn if below threshold but still return best available
    if best_score < min_sharpness:
        pass  # Caller can check score and decide

    return best_idx, best_frame, best_score


# ---------------------------------------------------------------------------
# Illumination Normalization
# ---------------------------------------------------------------------------


def normalize_illumination(
    image: np.ndarray,
    *,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """Normalize illumination for consistent appearance.

    Supports multiple methods:
      - "clahe": Contrast Limited Adaptive Histogram Equalization (recommended)
      - "histogram": Global histogram equalization
      - "white_balance": Gray-world white balance

    Args:
        image: RGB image, float32 [0, 1], shape (H, W, 3).
        method: Normalization method ("clahe", "histogram", "white_balance").
        clip_limit: CLAHE clip limit (only for method="clahe").
        tile_size: CLAHE tile size (only for method="clahe").

    Returns:
        Normalized RGB image, float32 [0, 1], same shape.
    """
    if method == "clahe":
        return _apply_clahe(image, clip_limit=clip_limit, tile_size=tile_size)
    elif method == "histogram":
        return _apply_histogram_equalization(image)
    elif method == "white_balance":
        return _apply_white_balance(image)
    else:
        raise ValueError(f"Unknown illumination method: {method}")


def _apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Works in LAB color space to preserve color relationships.
    Pure numpy implementation (no OpenCV dependency).
    """
    # Convert to LAB-like space (simplified: just work on luminance)
    lab = rgb_to_lab_approx(image)

    # Apply CLAHE to L channel
    L = lab[:, :, 0]
    L_eq = _clahe_channel(L, clip_limit=clip_limit, tile_size=tile_size)
    lab[:, :, 0] = L_eq

    # Convert back to RGB
    return lab_to_rgb_approx(lab)


def _clahe_channel(
    channel: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """Apply CLAHE to a single channel (simplified implementation)."""
    h, w = channel.shape

    # For small images, fall back to global histogram equalization
    if h < tile_size * 2 or w < tile_size * 2:
        return _histogram_equalize_channel(channel)

    # Tile-based processing
    result = np.zeros_like(channel)
    n_tiles_h = max(1, h // tile_size)
    n_tiles_w = max(1, w // tile_size)

    for i in range(n_tiles_h):
        for j in range(n_tiles_w):
            y0 = i * tile_size
            y1 = min((i + 1) * tile_size, h)
            x0 = j * tile_size
            x1 = min((j + 1) * tile_size, w)

            tile = channel[y0:y1, x0:x1]

            # Compute histogram
            hist, _ = np.histogram(tile.flatten(), bins=256, range=(0, 1))

            # Clip histogram
            if clip_limit > 0:
                excess = np.sum(np.maximum(hist - clip_limit * tile.size / 256, 0))
                hist = np.minimum(hist, clip_limit * tile.size / 256)
                hist += excess / 256  # Redistribute excess

            # Build CDF
            cdf = np.cumsum(hist)
            cdf = cdf / cdf[-1] if cdf[-1] > 0 else cdf

            # Apply mapping
            tile_eq = np.interp(tile.flatten(), np.linspace(0, 1, 256), cdf)
            result[y0:y1, x0:x1] = tile_eq.reshape(tile.shape)

    return result.astype(np.float32)


def _apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to RGB image."""
    # Convert to grayscale-like luminance channel
    lab = rgb_to_lab_approx(image)
    lab[:, :, 0] = _histogram_equalize_channel(lab[:, :, 0])
    return lab_to_rgb_approx(lab)


def _histogram_equalize_channel(channel: np.ndarray) -> np.ndarray:
    """Histogram equalization for a single channel."""
    hist, bins = np.histogram(channel.flatten(), bins=256, range=(0, 1))
    cdf = np.cumsum(hist).astype(np.float32)
    cdf = cdf / cdf[-1] if cdf[-1] > 0 else cdf
    return np.interp(channel.flatten(), np.linspace(0, 1, 256), cdf).reshape(channel.shape).astype(np.float32)


def _apply_white_balance(image: np.ndarray) -> np.ndarray:
    """Apply gray-world white balance assumption.

    Assumes the average color in the scene should be neutral gray.
    """
    # Compute per-channel means
    means = image.mean(axis=(0, 1))
    gray_mean = means.mean()

    # Scale factors to make each channel average equal to overall average
    if gray_mean > 0:
        scales = gray_mean / (means + 1e-8)
    else:
        scales = np.ones(3)

    # Apply scaling
    result = image * scales[None, None, :]
    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Perspective Correction (Stub)
# ---------------------------------------------------------------------------


def correct_perspective(
    image: np.ndarray,
    corners: np.ndarray | None = None,
    *,
    auto_detect: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Correct perspective distortion to get a fronto-parallel view.

    TODO: Implement full perspective correction using:
      1. Corner detection (Harris, contour-based)
      2. Homography estimation
      3. Warp to canonical rectangle

    Current implementation is a stub that returns the input unchanged.

    Args:
        image: RGB image, float32 [0, 1], shape (H, W, 3).
        corners: Optional 4x2 array of corner points [(x, y), ...].
                 If None and auto_detect=True, attempt to detect corners.
        auto_detect: Whether to auto-detect corners if not provided.

    Returns:
        Tuple of (corrected_image, detected_corners).
        detected_corners is None if detection failed or was not attempted.

    Note:
        This is a STUB implementation. Full implementation requires:
        - Edge detection (Canny)
        - Line detection (Hough transform)
        - Quadrilateral fitting
        - Homography computation
        - Perspective warp
    """
    # TODO: Implement corner detection
    # corners = _detect_note_corners(image) if auto_detect else corners

    # TODO: Compute homography matrix
    # if corners is not None:
    #     H = _compute_homography(corners, target_corners)
    #     corrected = _warp_perspective(image, H)
    #     return corrected, corners

    # Stub: return original image
    return image.copy(), None


def _detect_note_corners(image: np.ndarray) -> np.ndarray | None:
    """Detect the four corners of a currency note.

    TODO: Implement using:
      1. Canny edge detection
      2. Hough line detection
      3. Line intersection finding
      4. Quadrilateral validation

    Returns:
        4x2 array of corner coordinates, or None if detection fails.
    """
    # Stub implementation
    return None


def _compute_homography(
    src_corners: np.ndarray,
    dst_corners: np.ndarray,
) -> np.ndarray:
    """Compute 3x3 homography matrix from point correspondences.

    TODO: Implement using Direct Linear Transform (DLT) algorithm.

    Args:
        src_corners: 4x2 source corner coordinates.
        dst_corners: 4x2 destination corner coordinates.

    Returns:
        3x3 homography matrix H such that dst = H @ src.
    """
    # Stub: return identity
    return np.eye(3, dtype=np.float32)


# ---------------------------------------------------------------------------
# Orientation Alignment (Stub)
# ---------------------------------------------------------------------------


def align_orientation(
    image: np.ndarray,
    *,
    target_orientation: int = 0,
    auto_detect: bool = True,
) -> tuple[np.ndarray, int]:
    """Align note to canonical orientation (portrait/landscape, right-side up).

    TODO: Implement full orientation detection using:
      1. Text/serial number orientation detection
      2. Denomination position analysis
      3. Template matching

    Current implementation is a stub that returns input unchanged.

    Args:
        image: RGB image, float32 [0, 1], shape (H, W, 3).
        target_orientation: Target orientation in degrees (0, 90, 180, 270).
        auto_detect: Whether to auto-detect current orientation.

    Returns:
        Tuple of (aligned_image, rotation_applied).
        rotation_applied is the clockwise rotation in degrees.

    Note:
        This is a STUB implementation. Full implementation requires:
        - OCR or text direction detection
        - Feature-based orientation classification
        - Template matching against known denominations
    """
    # TODO: Detect current orientation
    # detected_rotation = _detect_orientation(image) if auto_detect else 0

    # TODO: Rotate to target orientation
    # rotation_needed = (target_orientation - detected_rotation) % 360
    # if rotation_needed != 0:
    #     aligned = _rotate_image(image, rotation_needed)
    #     return aligned, rotation_needed

    # Stub: return original image
    return image.copy(), 0


def rotate_90(image: np.ndarray, k: int = 1) -> np.ndarray:
    """Rotate image by 90 degrees clockwise, k times.

    Args:
        image: RGB image, shape (H, W, 3).
        k: Number of 90-degree clockwise rotations.

    Returns:
        Rotated image.
    """
    # np.rot90 rotates counter-clockwise, so we use -k
    return np.rot90(image, k=-k, axes=(0, 1)).copy()


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    """Flip image horizontally."""
    return np.fliplr(image).copy()


def flip_vertical(image: np.ndarray) -> np.ndarray:
    """Flip image vertically."""
    return np.flipud(image).copy()


# ---------------------------------------------------------------------------
# ROI Cropping
# ---------------------------------------------------------------------------


def crop_roi(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    padding: int = 0,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Crop region of interest from image with optional padding.

    Handles edge cases where ROI extends beyond image boundaries
    by padding with the specified value.

    Args:
        image: RGB image, shape (H, W, 3).
        x: Left edge of ROI (can be negative).
        y: Top edge of ROI (can be negative).
        width: ROI width.
        height: ROI height.
        padding: Extra padding around ROI.
        pad_value: Value to use for out-of-bounds pixels.

    Returns:
        Cropped region, shape (height + 2*padding, width + 2*padding, 3).

    Example:
        >>> from currency_guard.core.schemas import BoundingBox
        >>> bbox = BoundingBox(x=10, y=20, width=100, height=50)
        >>> roi = crop_roi(image, bbox.x, bbox.y, bbox.width, bbox.height)
    """
    img_h, img_w = image.shape[:2]

    # Add padding to coordinates
    x0 = x - padding
    y0 = y - padding
    x1 = x + width + padding
    y1 = y + height + padding

    # Calculate output dimensions
    out_h = y1 - y0
    out_w = x1 - x0
    n_channels = image.shape[2] if image.ndim == 3 else 1

    # Initialize output with pad value
    if image.ndim == 3:
        result = np.full((out_h, out_w, n_channels), pad_value, dtype=image.dtype)
    else:
        result = np.full((out_h, out_w), pad_value, dtype=image.dtype)

    # Calculate valid regions
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(img_w, x1)
    src_y1 = min(img_h, y1)

    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    # Copy valid region
    if src_x1 > src_x0 and src_y1 > src_y0:
        result[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]

    return result


def crop_roi_from_bbox(
    image: np.ndarray,
    bbox: "BoundingBox",  # type: ignore[name-defined]
    *,
    padding: int = 0,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Crop ROI using a BoundingBox object.

    Convenience wrapper around crop_roi().

    Args:
        image: RGB image, shape (H, W, 3).
        bbox: BoundingBox with x, y, width, height.
        padding: Extra padding around ROI.
        pad_value: Value for out-of-bounds pixels.

    Returns:
        Cropped region.
    """
    return crop_roi(
        image,
        bbox.x,
        bbox.y,
        bbox.width,
        bbox.height,
        padding=padding,
        pad_value=pad_value,
    )


# ---------------------------------------------------------------------------
# Resize
# ---------------------------------------------------------------------------


def resize_image(
    image: np.ndarray,
    out_size: tuple[int, int],
    *,
    method: str = "bilinear",
) -> np.ndarray:
    """Resize image to target size.

    Args:
        image: Input image, shape (H, W, 3) or (H, W).
        out_size: Target (width, height).
        method: Interpolation method ("nearest", "bilinear").

    Returns:
        Resized image.
    """
    if method == "nearest":
        return _resize_nearest(image, out_size)
    elif method == "bilinear":
        return _resize_bilinear(image, out_size)
    else:
        raise ValueError(f"Unknown resize method: {method}")


def _resize_nearest(x: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize (fast, no anti-aliasing)."""
    out_w, out_h = out_size
    in_h, in_w = x.shape[0], x.shape[1]
    ys = (np.linspace(0, in_h - 1, out_h)).astype(int)
    xs = (np.linspace(0, in_w - 1, out_w)).astype(int)
    return x[ys][:, xs]


def _resize_bilinear(x: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """Bilinear interpolation resize."""
    out_w, out_h = out_size
    in_h, in_w = x.shape[:2]

    # Create coordinate grids
    y_out = np.linspace(0, in_h - 1, out_h)
    x_out = np.linspace(0, in_w - 1, out_w)

    y_floor = np.floor(y_out).astype(int)
    x_floor = np.floor(x_out).astype(int)
    y_ceil = np.minimum(y_floor + 1, in_h - 1)
    x_ceil = np.minimum(x_floor + 1, in_w - 1)

    y_frac = y_out - y_floor
    x_frac = x_out - x_floor

    # Interpolate
    if x.ndim == 3:
        result = np.zeros((out_h, out_w, x.shape[2]), dtype=x.dtype)
        for c in range(x.shape[2]):
            for i, (yf, yc, yw) in enumerate(zip(y_floor, y_ceil, y_frac)):
                top = x[yf, :, c]
                bot = x[yc, :, c]
                row = top * (1 - yw) + bot * yw
                for j, (xf, xc, xw) in enumerate(zip(x_floor, x_ceil, x_frac)):
                    result[i, j, c] = row[xf] * (1 - xw) + row[xc] * xw
    else:
        result = np.zeros((out_h, out_w), dtype=x.dtype)
        for i, (yf, yc, yw) in enumerate(zip(y_floor, y_ceil, y_frac)):
            top = x[yf, :]
            bot = x[yc, :]
            row = top * (1 - yw) + bot * yw
            for j, (xf, xc, xw) in enumerate(zip(x_floor, x_ceil, x_frac)):
                result[i, j] = row[xf] * (1 - xw) + row[xc] * xw

    return result.astype(x.dtype)


# ---------------------------------------------------------------------------
# Color Space Utilities
# ---------------------------------------------------------------------------


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale using standard weights."""
    return (0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]).astype(np.float32)


def rgb_to_lab_approx(image: np.ndarray) -> np.ndarray:
    """Approximate RGB to LAB conversion (simplified, no full color science).

    This is a simplified version that separates luminance from chrominance.
    Not colorimetrically accurate but sufficient for preprocessing.
    """
    # Luminance (L channel) - weighted average
    L = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

    # Chrominance (simplified a, b channels)
    a = image[:, :, 0] - image[:, :, 1]  # R - G
    b = image[:, :, 2] - (image[:, :, 0] + image[:, :, 1]) / 2  # B - (R+G)/2

    # Scale to [0, 1] range
    a = (a + 1) / 2
    b = (b + 1) / 2

    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_rgb_approx(lab: np.ndarray) -> np.ndarray:
    """Approximate LAB to RGB conversion (inverse of rgb_to_lab_approx)."""
    L = lab[:, :, 0]
    a = lab[:, :, 1] * 2 - 1  # Scale back
    b = lab[:, :, 2] * 2 - 1

    # Reconstruct RGB (simplified inverse)
    # This is an approximation that preserves luminance
    R = L + 0.5 * a + 0.33 * b
    G = L - 0.5 * a + 0.33 * b
    B = L + 0.67 * b

    result = np.stack([R, G, B], axis=-1)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Full Preprocessing Pipeline
# ---------------------------------------------------------------------------


def preprocess_rgb01(x: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Apply full preprocessing pipeline to an RGB image.

    Pipeline steps (in order):
      1. Illumination normalization (if enabled)
      2. Perspective correction (if enabled, currently stub)
      3. Orientation alignment (if enabled, currently stub)
      4. Resize to canonical size

    Args:
        x: RGB float array in [0, 1], shape (H, W, 3).
        spec: Preprocessing parameters.

    Returns:
        Preprocessed RGB float array in [0, 1], shape (out_H, out_W, 3).
    """
    result = x.copy()

    # Step 1: Illumination normalization
    if spec.normalize_illumination:
        result = normalize_illumination(result, method="clahe")

    # Step 2: Perspective correction (stub)
    if spec.apply_perspective_correction:
        result, _ = correct_perspective(result)

    # Step 3: Orientation alignment (stub)
    if spec.apply_alignment:
        result, _ = align_orientation(result)

    # Step 4: Resize to canonical size
    result = resize_image(result, spec.out_size, method="bilinear")

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def preprocess_frame_sequence(
    frames: Sequence[np.ndarray],
    spec: PreprocessSpec,
    *,
    select_best: bool = True,
    min_sharpness: float = 0.001,
) -> tuple[np.ndarray, dict]:
    """Preprocess a sequence of frames, selecting the best one.

    Combines best-frame selection with full preprocessing.

    Args:
        frames: Sequence of RGB images.
        spec: Preprocessing specification.
        select_best: Whether to select the sharpest frame.
        min_sharpness: Minimum acceptable sharpness.

    Returns:
        Tuple of (preprocessed_image, metadata).
        metadata contains: {"selected_index", "sharpness_score"}.
    """
    if select_best and len(frames) > 1:
        idx, best_frame, score = select_best_frame(frames, min_sharpness)
    else:
        idx = 0
        best_frame = frames[0]
        score = compute_sharpness_score(best_frame)

    preprocessed = preprocess_rgb01(best_frame, spec)

    metadata = {
        "selected_index": idx,
        "sharpness_score": score,
    }

    return preprocessed, metadata
