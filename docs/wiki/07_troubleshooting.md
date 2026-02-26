# 07 — Troubleshooting

Common errors encountered when setting up or running the system, with diagnosis and exact fixes.

---

## Installation errors

### `ModuleNotFoundError: No module named 'cv2'`

**Cause**: OpenCV not installed, or the wrong OpenCV variant.

```bash
# Fix — install the contrib variant (includes SIFT):
pip install "opencv-contrib-python>=4.8"

# If both opencv-python and opencv-contrib-python are installed:
pip uninstall opencv-python opencv-contrib-python -y
pip install "opencv-contrib-python>=4.8"
```

---

### `AttributeError: module 'cv2' has no attribute 'SIFT_create'`

**Cause**: `opencv-python` (headless) is installed instead of `opencv-contrib-python`.

```bash
pip uninstall opencv-python -y
pip install "opencv-contrib-python>=4.8"
```

---

### `ERROR: No matching distribution found for torch>=2.1`

**Cause**: pip is using an old index or wrong Python version.

```bash
# Check Python version first:
python --version   # Must be 3.10+

# Use the official PyTorch install command for your platform:
# https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## Import and path errors

### `ModuleNotFoundError: No module named 'modules'`

**Cause**: `scripts/run_pipeline.py` still uses the pre-refactor import paths (`from modules.X import Y`).

**Fixes** (choose one):

```bash
# Option A — temporary PYTHONPATH hack (not recommended):
PYTHONPATH="src" python scripts/run_pipeline.py

# Option B — fix the imports properly (recommended):
# Edit scripts/run_pipeline.py and replace:
#   from modules.preprocessing import ImagePreprocessor
# with:
#   from intelligent_scene_analysis_system.preprocessing import ImagePreprocessor
# (and so on for all 10 module imports)
```

---

### `ModuleNotFoundError: No module named 'intelligent_scene_analysis_system'`

**Cause**: Package is not installed in editable mode.

```bash
# From the repo root:
pip install -e .
```

---

## Runtime errors

### `ValueError: Could not load image: ...`

**Cause**: The file path is wrong, or OpenCV can't read the format.

```python
# Check if file exists:
from pathlib import Path
print(Path("data/sample.jpg").exists())  # Should print True

# Check OpenCV support for the format:
import cv2
img = cv2.imread("data/sample.jpg")
print(img)  # None means imread failed
```

**Common causes**: wrong working directory, file has uppercase extension (`.JPG`), or the file is corrupted.

---

### `ValueError: Camera not calibrated. Run calibrate_camera first.`

**Cause**: `GeometricTransforms.undistort_image()` called before `calibrate_camera()`.

```python
geo = GeometricTransforms()
# Must calibrate first:
K, D, _, _ = geo.calibrate_camera(obj_pts, img_pts, image_size)
# Now you can undistort:
undistorted = geo.undistort_image(image)
```

---

### `ValueError: Initialize tracking first`

**Cause**: `MotionAnalyzer.track_features()` called without calling `initialize_tracking_points()` first.

```python
ma = MotionAnalyzer()
ma.initialize_tracking_points(first_frame)  # Must come first
# Now track on subsequent frames:
curr_pts, prev_pts = ma.track_features(next_frame)
```

---

### `RuntimeError: Expected all tensors on the same device`

**Cause**: Image and model are on different devices.

```python
# Always use the same DeepLearningCV instance:
dl = DeepLearningCV()           # sets self.device
model = dl.load_pretrained_resnet()   # model moved to self.device
preds = dl.classify_image(model, image)  # transform also uses self.device
```

---

### `UserWarning: The parameter 'pretrained' is deprecated`

**Cause**: `deep_learning.py` uses the old TorchVision API (pre-0.13).

This is a warning, not an error — the code still works. See [Challenge #2](06_current_challenges.md) for the long-term fix.

---

### OpenCV window hangs / never closes (motion tracking)

**Cause**: `cv2.imshow` + `cv2.waitKey` require an active event loop; on macOS this must run on the main thread.

```python
# Always pair imshow with:
cv2.waitKey(30) & 0xFF

# And clean up after the loop:
cap.release()
cv2.destroyAllWindows()
```

If running inside a Jupyter notebook, `cv2.imshow` is not supported — use `matplotlib.pyplot.imshow` with `plt.pause()` instead.

---

### `TypeError` in `FrequencyDomain.remove_periodic_noise`

**Cause**: Known bug — the method attempts `cv2.circle` on a complex NumPy array.

```python
# Workaround: build the notch mask separately:
import numpy as np, cv2
fft = freq.fft_2d(gray)
rows, cols = gray.shape
crow, ccol = rows // 2, cols // 2
mask = np.ones((rows, cols), dtype=np.float64)
for (u, v) in noise_frequencies:
    cv2.circle(mask, (ccol + v, crow + u), 5, 0, -1)
    cv2.circle(mask, (ccol - v, crow - u), 5, 0, -1)
result = freq.ifft_2d(fft * mask)
```

---

## Test failures

### `FAILED tests/test_preprocessing.py - ImportError`

```bash
# Ensure package is installed in editable mode from repo root:
pip install -e ".[dev]"
pytest
```

### Tests pass locally but fail in CI

**Cause**: SIFT or torch not available in the CI container.

```bash
# In conftest.py fixtures, no OpenCV is imported (by design) — 
# this is intentional for hermetic CI. If a new test needs cv2,
# add a skipif marker:
import pytest, cv2
pytestmark = pytest.mark.skipif(
    not hasattr(cv2, 'SIFT_create'),
    reason="opencv-contrib required"
)
```

---

## Performance tips

| Problem | Fix |
|---|---|
| Deep learning inference is slow | Set `PYTORCH_ENABLE_MPS_FALLBACK=1` and ensure MPS/CUDA is available |
| StereoBM disparity is very noisy | Switch to `compute_disparity_sgbm()` for better quality |
| SIFT detects too many/few keypoints | Tune `nfeatures`, `contrastThreshold`, and `edgeThreshold` in `cv2.SIFT_create()` |
| Bilateral filter is slow | Reduce `d` (diameter) parameter; `d=5` is much faster than `d=9` |
| Memory error loading large video | Process frames in batches; release old frame references explicitly |
