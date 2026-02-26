"""
Shared pytest fixtures for the intelligent_scene_analysis_system test suite.

Fixtures here are deliberately synthetic — no real images are read from disk.
That keeps the suite fast, hermetic, and CI-friendly regardless of whether a
test dataset is present on the machine running the tests.
"""
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Image shape constants — centralised so that tests stay consistent with each
# other without magic numbers scattered everywhere.
# ---------------------------------------------------------------------------
H, W = 128, 128  # Smallish but not so small that edge-detection tests are trivial.


@pytest.fixture(scope="session")
def synthetic_bgr_image() -> np.ndarray:
    """A deterministic 3-channel uint8 image containing a white circle on a
    mid-grey background.

    Using a geometric primitive (rather than random noise) is intentional: it
    gives edge-detection and morphological tests a stable, predictable signal
    to assert against. ``scope="session"`` avoids recreating the array on
    every test; the fixture is read-only so sharing is safe.

    Returns:
        np.ndarray: Shape (H, W, 3), dtype uint8, channel order BGR.
    """
    # Start with a uniform mid-grey canvas so that intensity-based tests don't
    # accidentally pass just because pixels saturate at 0 or 255.
    img = np.full((H, W, 3), fill_value=128, dtype=np.uint8)

    # Place a solid white circle in the centre.  The radius is chosen to leave
    # a meaningful grey border — important for algorithms that examine context
    # around object boundaries.
    centre = (W // 2, H // 2)
    radius = min(H, W) // 4

    # Build a boolean mask via broadcasting instead of cv2.circle so this
    # fixture has no OpenCV import (keeps conftest importable even when the
    # headless opencv build is absent in a minimal test environment).
    ys, xs = np.ogrid[:H, :W]
    mask = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= radius**2
    img[mask] = 255  # White circle, BGR or RGB — it's the same for white.

    return img


@pytest.fixture(scope="session")
def synthetic_rgb_image(synthetic_bgr_image: np.ndarray) -> np.ndarray:
    """RGB view of the synthetic image (channel order swapped).

    Derived from ``synthetic_bgr_image`` to guarantee the two fixtures are
    pixel-for-pixel consistent — tests that compare BGR and RGB versions don't
    have to worry about fixture divergence.

    Returns:
        np.ndarray: Shape (H, W, 3), dtype uint8, channel order RGB.
    """
    # For a grey image with a white circle, BGR==RGB, but we do the explicit
    # flip anyway so this fixture is correct for any future fixture changes.
    return synthetic_bgr_image[:, :, ::-1].copy()


@pytest.fixture(scope="session")
def stereo_image_pair(synthetic_bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic left/right stereo pair derived from a single base image.

    The right image is the left image shifted by a fixed horizontal disparity.
    This is a deliberate simplification — real stereo pairs have complex
    rectification geometry — but it gives disparity-estimation tests a
    ground-truth baseline without requiring a calibrated camera.

    Returns:
        tuple[np.ndarray, np.ndarray]: (left, right), both (H, W, 3) uint8.
    """
    disparity_px = 8  # Enough to be detectable; small enough not to lose most of the circle.
    left = synthetic_bgr_image.copy()

    # Shift the right image leftward by rolling columns, then zero-fill the
    # wrapped region so it doesn't look like valid image content.
    right = np.roll(synthetic_bgr_image, shift=-disparity_px, axis=1)
    right[:, -disparity_px:] = 0  # Blank the artefact columns from np.roll.

    return left, right


@pytest.fixture()
def grayscale_image(synthetic_bgr_image: np.ndarray) -> np.ndarray:
    """Single-channel version of the synthetic image.

    Uses a function-scoped fixture (default) because some tests mutate the
    array in-place, and a session-scoped source would mislead later tests.

    Returns:
        np.ndarray: Shape (H, W), dtype uint8.
    """
    # Weighted luminance conversion — the same formula OpenCV uses internally
    # for COLOR_BGR2GRAY, so results are comparable to cv2 output in tests.
    r = synthetic_bgr_image[:, :, 2].astype(np.float32)
    g = synthetic_bgr_image[:, :, 1].astype(np.float32)
    b = synthetic_bgr_image[:, :, 0].astype(np.float32)
    gray = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
    return gray
