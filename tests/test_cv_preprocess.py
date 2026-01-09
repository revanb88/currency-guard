"""Unit tests for CV preprocessing pipeline.

Tests use small generated numpy images to verify each utility.
"""

from __future__ import annotations

import numpy as np
import pytest

from currency_guard.cv.preprocess import (
    PreprocessSpec,
    compute_sharpness_score,
    correct_perspective,
    crop_roi,
    align_orientation,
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


# ---------------------------------------------------------------------------
# Fixtures: Generate test images
# ---------------------------------------------------------------------------


@pytest.fixture
def sharp_image() -> np.ndarray:
    """Generate a sharp image with high-frequency content."""
    rng = np.random.default_rng(42)
    # Create checkerboard pattern (high frequency = sharp)
    h, w = 64, 128
    checker = np.zeros((h, w), dtype=np.float32)
    checker[::2, ::2] = 1.0
    checker[1::2, 1::2] = 1.0
    # Add some noise
    checker += rng.random((h, w)).astype(np.float32) * 0.1
    # Convert to RGB
    return np.stack([checker, checker * 0.8, checker * 0.6], axis=-1).astype(np.float32)


@pytest.fixture
def blurry_image() -> np.ndarray:
    """Generate a blurry image with low-frequency content."""
    h, w = 64, 128
    # Create smooth gradient (low frequency = blurry)
    y = np.linspace(0, 1, h).reshape(-1, 1)
    x = np.linspace(0, 1, w).reshape(1, -1)
    gradient = (y * 0.5 + x * 0.5).astype(np.float32)
    return np.stack([gradient, gradient, gradient], axis=-1)


@pytest.fixture
def dark_image() -> np.ndarray:
    """Generate a dark (low light) image."""
    h, w = 64, 128
    rng = np.random.default_rng(123)
    return (rng.random((h, w, 3)) * 0.1).astype(np.float32)


@pytest.fixture
def bright_image() -> np.ndarray:
    """Generate a bright (well-lit) image."""
    h, w = 64, 128
    rng = np.random.default_rng(456)
    return (0.5 + rng.random((h, w, 3)) * 0.4).astype(np.float32)


@pytest.fixture
def random_image() -> np.ndarray:
    """Generate a random RGB image."""
    rng = np.random.default_rng(789)
    return rng.random((64, 128, 3)).astype(np.float32)


# ---------------------------------------------------------------------------
# Test: Sharpness Score
# ---------------------------------------------------------------------------


class TestSharpnessScore:
    """Tests for compute_sharpness_score()."""

    def test_sharp_image_has_high_score(self, sharp_image: np.ndarray) -> None:
        """Sharp images should have higher sharpness scores."""
        score = compute_sharpness_score(sharp_image)
        assert score > 0.01, f"Sharp image should have score > 0.01, got {score}"

    def test_blurry_image_has_low_score(self, blurry_image: np.ndarray) -> None:
        """Blurry images should have lower sharpness scores."""
        score = compute_sharpness_score(blurry_image)
        assert score < 0.01, f"Blurry image should have score < 0.01, got {score}"

    def test_sharp_vs_blurry(
        self, sharp_image: np.ndarray, blurry_image: np.ndarray
    ) -> None:
        """Sharp image should have higher score than blurry image."""
        sharp_score = compute_sharpness_score(sharp_image)
        blurry_score = compute_sharpness_score(blurry_image)
        assert sharp_score > blurry_score

    def test_grayscale_input(self) -> None:
        """Should handle grayscale input."""
        gray = np.random.rand(64, 128).astype(np.float32)
        score = compute_sharpness_score(gray)
        assert isinstance(score, float)
        assert score >= 0

    def test_tiny_image(self) -> None:
        """Should handle very small images gracefully."""
        tiny = np.random.rand(2, 2, 3).astype(np.float32)
        score = compute_sharpness_score(tiny)
        assert score == 0.0  # Too small for Laplacian


# ---------------------------------------------------------------------------
# Test: Best Frame Selection
# ---------------------------------------------------------------------------


class TestBestFrameSelection:
    """Tests for select_best_frame()."""

    def test_selects_sharpest(
        self, sharp_image: np.ndarray, blurry_image: np.ndarray
    ) -> None:
        """Should select the sharpest frame from a sequence."""
        frames = [blurry_image, sharp_image, blurry_image]
        idx, best, score = select_best_frame(frames)
        assert idx == 1, "Should select middle (sharp) frame"
        assert np.array_equal(best, sharp_image)

    def test_single_frame(self, random_image: np.ndarray) -> None:
        """Should handle single-frame input."""
        idx, best, score = select_best_frame([random_image])
        assert idx == 0
        assert np.array_equal(best, random_image)
        assert score >= 0

    def test_empty_raises(self) -> None:
        """Should raise on empty input."""
        with pytest.raises(ValueError, match="empty"):
            select_best_frame([])

    def test_returns_score(self, sharp_image: np.ndarray) -> None:
        """Should return sharpness score."""
        _, _, score = select_best_frame([sharp_image])
        assert isinstance(score, float)
        assert score > 0


# ---------------------------------------------------------------------------
# Test: Illumination Normalization
# ---------------------------------------------------------------------------


class TestIlluminationNormalization:
    """Tests for normalize_illumination()."""

    def test_clahe_method(self, dark_image: np.ndarray) -> None:
        """CLAHE should increase contrast in dark images."""
        result = normalize_illumination(dark_image, method="clahe")
        assert result.shape == dark_image.shape
        assert result.dtype == np.float32
        # Should increase brightness
        assert result.mean() > dark_image.mean()

    def test_histogram_method(self, dark_image: np.ndarray) -> None:
        """Histogram equalization should spread values."""
        result = normalize_illumination(dark_image, method="histogram")
        assert result.shape == dark_image.shape
        assert result.dtype == np.float32

    def test_white_balance_method(self, random_image: np.ndarray) -> None:
        """White balance should normalize channel means."""
        result = normalize_illumination(random_image, method="white_balance")
        assert result.shape == random_image.shape
        # Channel means should be closer together
        means = result.mean(axis=(0, 1))
        assert np.std(means) <= np.std(random_image.mean(axis=(0, 1))) + 0.01

    def test_invalid_method(self, random_image: np.ndarray) -> None:
        """Should raise on invalid method."""
        with pytest.raises(ValueError, match="Unknown"):
            normalize_illumination(random_image, method="invalid")

    def test_output_range(self, random_image: np.ndarray) -> None:
        """Output should be in [0, 1] range."""
        result = normalize_illumination(random_image, method="clahe")
        assert result.min() >= 0.0
        assert result.max() <= 1.0


# ---------------------------------------------------------------------------
# Test: Perspective Correction (Stub)
# ---------------------------------------------------------------------------


class TestPerspectiveCorrection:
    """Tests for correct_perspective() stub."""

    def test_stub_returns_copy(self, random_image: np.ndarray) -> None:
        """Stub should return a copy of the input."""
        result, corners = correct_perspective(random_image)
        assert result.shape == random_image.shape
        assert np.allclose(result, random_image)
        assert corners is None  # Stub doesn't detect corners

    def test_does_not_modify_input(self, random_image: np.ndarray) -> None:
        """Should not modify the input array."""
        original = random_image.copy()
        correct_perspective(random_image)
        assert np.array_equal(random_image, original)


# ---------------------------------------------------------------------------
# Test: Orientation Alignment (Stub)
# ---------------------------------------------------------------------------


class TestOrientationAlignment:
    """Tests for align_orientation() stub and rotation utilities."""

    def test_stub_returns_copy(self, random_image: np.ndarray) -> None:
        """Stub should return a copy with no rotation."""
        result, rotation = align_orientation(random_image)
        assert result.shape == random_image.shape
        assert np.allclose(result, random_image)
        assert rotation == 0

    def test_rotate_90(self, random_image: np.ndarray) -> None:
        """rotate_90 should rotate correctly."""
        h, w = random_image.shape[:2]
        rotated = rotate_90(random_image, k=1)
        assert rotated.shape == (w, h, 3)  # Dimensions swap
        # Rotate 4 times should return to original
        result = random_image
        for _ in range(4):
            result = rotate_90(result, k=1)
        assert np.allclose(result, random_image)

    def test_flip_horizontal(self, random_image: np.ndarray) -> None:
        """flip_horizontal should mirror horizontally."""
        flipped = flip_horizontal(random_image)
        assert flipped.shape == random_image.shape
        # First column should equal last column of original
        assert np.allclose(flipped[:, 0, :], random_image[:, -1, :])

    def test_flip_vertical(self, random_image: np.ndarray) -> None:
        """flip_vertical should mirror vertically."""
        flipped = flip_vertical(random_image)
        assert flipped.shape == random_image.shape
        # First row should equal last row of original
        assert np.allclose(flipped[0, :, :], random_image[-1, :, :])


# ---------------------------------------------------------------------------
# Test: ROI Cropping
# ---------------------------------------------------------------------------


class TestROICropping:
    """Tests for crop_roi()."""

    def test_basic_crop(self, random_image: np.ndarray) -> None:
        """Should extract correct region."""
        roi = crop_roi(random_image, x=10, y=5, width=20, height=15)
        assert roi.shape == (15, 20, 3)
        assert np.allclose(roi, random_image[5:20, 10:30, :])

    def test_crop_with_padding(self, random_image: np.ndarray) -> None:
        """Should add padding around ROI."""
        roi = crop_roi(random_image, x=10, y=5, width=20, height=15, padding=5)
        assert roi.shape == (25, 30, 3)  # 15+10, 20+10

    def test_crop_at_edge(self, random_image: np.ndarray) -> None:
        """Should handle ROI at image edge with padding."""
        h, w = random_image.shape[:2]
        roi = crop_roi(
            random_image,
            x=w - 10,
            y=h - 10,
            width=20,
            height=20,
            pad_value=0.5,
        )
        assert roi.shape == (20, 20, 3)
        # Part of ROI should be padded
        assert np.any(roi == 0.5)

    def test_crop_fully_outside(self) -> None:
        """Should return padded region if completely outside."""
        img = np.ones((64, 128, 3), dtype=np.float32)
        roi = crop_roi(img, x=200, y=100, width=10, height=10, pad_value=0.0)
        assert roi.shape == (10, 10, 3)
        assert np.all(roi == 0.0)

    def test_negative_coordinates(self, random_image: np.ndarray) -> None:
        """Should handle negative coordinates with padding."""
        roi = crop_roi(
            random_image, x=-5, y=-5, width=20, height=20, pad_value=0.0
        )
        assert roi.shape == (20, 20, 3)


# ---------------------------------------------------------------------------
# Test: Resize
# ---------------------------------------------------------------------------


class TestResize:
    """Tests for resize_image()."""

    def test_resize_nearest(self, random_image: np.ndarray) -> None:
        """Nearest-neighbor resize should work."""
        result = resize_image(random_image, (64, 32), method="nearest")
        assert result.shape == (32, 64, 3)

    def test_resize_bilinear(self, random_image: np.ndarray) -> None:
        """Bilinear resize should work."""
        result = resize_image(random_image, (64, 32), method="bilinear")
        assert result.shape == (32, 64, 3)

    def test_upscale(self, random_image: np.ndarray) -> None:
        """Should handle upscaling."""
        result = resize_image(random_image, (256, 128), method="bilinear")
        assert result.shape == (128, 256, 3)

    def test_grayscale_resize(self) -> None:
        """Should handle grayscale images."""
        gray = np.random.rand(64, 128).astype(np.float32)
        result = resize_image(gray, (32, 16), method="nearest")
        assert result.shape == (16, 32)

    def test_invalid_method(self, random_image: np.ndarray) -> None:
        """Should raise on invalid method."""
        with pytest.raises(ValueError, match="Unknown"):
            resize_image(random_image, (64, 32), method="cubic")


# ---------------------------------------------------------------------------
# Test: Color Conversion
# ---------------------------------------------------------------------------


class TestColorConversion:
    """Tests for color space conversions."""

    def test_rgb_to_gray(self, random_image: np.ndarray) -> None:
        """Should convert RGB to grayscale."""
        gray = rgb_to_gray(random_image)
        assert gray.shape == random_image.shape[:2]
        assert gray.dtype == np.float32
        # Grayscale should be weighted average
        expected = (
            0.299 * random_image[:, :, 0]
            + 0.587 * random_image[:, :, 1]
            + 0.114 * random_image[:, :, 2]
        )
        assert np.allclose(gray, expected)


# ---------------------------------------------------------------------------
# Test: Full Pipeline
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """Tests for preprocess_rgb01() and preprocess_frame_sequence()."""

    def test_preprocess_rgb01(self, random_image: np.ndarray) -> None:
        """Full preprocessing pipeline should work."""
        spec = PreprocessSpec(out_size=(64, 32), normalize_illumination=True)
        result = preprocess_rgb01(random_image, spec)
        assert result.shape == (32, 64, 3)
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_preprocess_frame_sequence(
        self, sharp_image: np.ndarray, blurry_image: np.ndarray
    ) -> None:
        """Should select best frame and preprocess."""
        frames = [blurry_image, sharp_image]
        spec = PreprocessSpec(out_size=(64, 32))
        result, metadata = preprocess_frame_sequence(frames, spec)

        assert result.shape == (32, 64, 3)
        assert metadata["selected_index"] == 1  # Sharp frame
        assert metadata["sharpness_score"] > 0

    def test_preprocess_spec_defaults(self, random_image: np.ndarray) -> None:
        """Default spec should work."""
        spec = PreprocessSpec()
        result = preprocess_rgb01(random_image, spec)
        assert result.shape == (64, 128, 3)  # Default (128, 64) = (W, H)
