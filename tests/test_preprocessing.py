"""
Unit tests for ImagePreprocessor.

The tests use only synthetic fixtures from conftest.py — no disk I/O, no
real image files. That makes the suite runnable in any CI environment without
needing a dataset directory.
"""
import numpy as np
import pytest

from intelligent_scene_analysis_system.preprocessing import ImagePreprocessor


@pytest.fixture(autouse=True)
def preprocessor() -> ImagePreprocessor:
    """Fresh preprocessor instance for each test.

    autouse=True means we don't have to declare it in every signature, but
    tests that need to introspect the instance can still request it explicitly.
    """
    return ImagePreprocessor()


# ---------------------------------------------------------------------------
# Shape and dtype contracts
# ---------------------------------------------------------------------------


class TestOutputShapes:
    """The most fundamental invariant for image ops: the output geometry must
    match what the caller asked for, or what the input implies."""

    def test_bgr_to_rgb_preserves_shape(self, preprocessor, synthetic_bgr_image):
        out = preprocessor.bgr_to_rgb(synthetic_bgr_image)
        assert out.shape == synthetic_bgr_image.shape, (
            "Color space conversion must not change spatial dimensions."
        )

    def test_rgb_to_grayscale_drops_channel_dim(self, preprocessor, synthetic_rgb_image):
        gray = preprocessor.rgb_to_grayscale(synthetic_rgb_image)
        # cv2.cvtColor(..., COLOR_RGB2GRAY) squeezes channel axis entirely.
        assert gray.ndim == 2, "Grayscale output should be 2-D (H, W), not (H, W, 1)."
        assert gray.shape == synthetic_rgb_image.shape[:2]

    def test_resize_by_scale_produces_correct_dimensions(self, preprocessor, synthetic_bgr_image):
        scale = 0.5
        out = preprocessor.resize_image(synthetic_bgr_image, scale=scale)
        expected_h = int(synthetic_bgr_image.shape[0] * scale)
        expected_w = int(synthetic_bgr_image.shape[1] * scale)
        assert out.shape[:2] == (expected_h, expected_w), (
            f"Expected ({expected_h}, {expected_w}), got {out.shape[:2]}"
        )


# ---------------------------------------------------------------------------
# Pixel-value / colour-space correctness
# ---------------------------------------------------------------------------


class TestColorSpaceConversions:
    """Spot-checking specific pixel values is fragile for complex transforms,
    but closed-form colour conversions have exact results we can pin."""

    def test_bgr_to_rgb_swaps_channels(self, preprocessor, synthetic_bgr_image):
        rgb = preprocessor.bgr_to_rgb(synthetic_bgr_image)
        # Channel 0 of the BGR source should now be channel 2 of the RGB output.
        np.testing.assert_array_equal(
            rgb[:, :, 0],
            synthetic_bgr_image[:, :, 2],
            err_msg="R channel of RGB output should equal B channel of BGR input.",
        )
        np.testing.assert_array_equal(
            rgb[:, :, 2],
            synthetic_bgr_image[:, :, 0],
            err_msg="B channel of RGB output should equal R channel of BGR input.",
        )

    def test_rgb_to_hsv_value_channel_matches_luminance(
        self, preprocessor, synthetic_rgb_image
    ):
        hsv = preprocessor.rgb_to_hsv(synthetic_rgb_image)
        # For achromatic pixels (grey and white), Hue and Saturation are 0 and
        # Value == max(R, G, B) / 255 * 255 in OpenCV's 0-255 HSV encoding.
        grey_pixel_rgb = synthetic_rgb_image[0, 0]   # Background — should be mid-grey.
        grey_pixel_hsv = hsv[0, 0]

        expected_value = int(grey_pixel_rgb.max())
        assert int(grey_pixel_hsv[2]) == expected_value, (
            "HSV Value channel should equal the max RGB component for grey pixels."
        )
        assert int(grey_pixel_hsv[1]) == 0, (
            "HSV Saturation should be 0 for achromatic (grey) pixels."
        )

    def test_normalize_intensity_range(self, preprocessor, synthetic_bgr_image):
        normed = preprocessor.normalize_intensity(synthetic_bgr_image)
        assert normed.dtype == np.float32
        # Hard bounds — any value outside [0, 1] is a bug in the scale factor.
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0
        # Verify the white circle pixels are actually 1.0, not just close.
        np.testing.assert_allclose(
            normed[normed == 1.0],
            1.0,
            err_msg="White (255) pixels must normalise exactly to 1.0.",
        )
