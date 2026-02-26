# 03 — API Reference

> **Context**: This is a pure Python library — there is no HTTP API, REST server, or web socket. The "API" documented here is the **public Python surface** that callers (scripts, notebooks, tests, future services) should depend on.

---

## Design contract

- All image inputs are `np.ndarray` with `dtype=uint8` unless otherwise noted.
- Colour-channel order follows **OpenCV convention (BGR)** unless a parameter name or docstring explicitly says RGB.
- All coordinate systems are **(x, y)** in pixel space measured from the top-left corner.
- Methods in the same module do **not** depend on each other's side effects; they can be called in any order unless stated (e.g. `GeometricTransforms.undistort_image` requires a prior `calibrate_camera` call).

---

## Stable public surface (import paths)

After `pip install -e .` the package is importable as:

```python
from intelligent_scene_analysis_system.preprocessing    import ImagePreprocessor
from intelligent_scene_analysis_system.filtering        import ImageFilter
from intelligent_scene_analysis_system.geometry         import GeometricTransforms
from intelligent_scene_analysis_system.detection        import ObjectDetector
from intelligent_scene_analysis_system.edges            import EdgeDetector
from intelligent_scene_analysis_system.binary_ops       import BinaryOperations
from intelligent_scene_analysis_system.frequency        import FrequencyDomain
from intelligent_scene_analysis_system.features         import FeatureDetector
from intelligent_scene_analysis_system.reconstruction_3d import Reconstruction3D
from intelligent_scene_analysis_system.motion           import MotionAnalyzer
from intelligent_scene_analysis_system.deep_learning    import DeepLearningCV, SimpleCNN
from intelligent_scene_analysis_system.utils            import (
    display_image, save_image, draw_bounding_boxes, overlay_mask,
    normalize_image, resize_maintain_aspect
)
```

> **Note**: `scripts/run_pipeline.py` still imports from the legacy `modules.*` namespace. Do **not** use `from modules.X import Y` in new code.

---

## Usage examples

### 1 — Load and preprocess an image

```python
from intelligent_scene_analysis_system.preprocessing import ImagePreprocessor
from pathlib import Path

pre = ImagePreprocessor()
bgr  = pre.load_image(Path("data/sample.jpg"))  # shape: (H, W, 3), uint8 BGR
rgb  = pre.bgr_to_rgb(bgr)
gray = pre.rgb_to_grayscale(rgb)
eq   = pre.histogram_equalization(rgb)          # contrast-enhanced RGB
```

### 2 — Edge detection pipeline

```python
from intelligent_scene_analysis_system.edges import EdgeDetector

det = EdgeDetector()
edges  = det.canny_edge(gray)                   # binary edge map
lines  = det.hough_lines_p(edges)               # [(x1,y1,x2,y2), ...]
canvas = det.draw_lines(bgr, lines)
```

### 3 — SIFT matching between two images

```python
from intelligent_scene_analysis_system.features import FeatureDetector

fd = FeatureDetector()
kp1, desc1 = fd.sift_features(gray_left)
kp2, desc2 = fd.sift_features(gray_right)
matches     = fd.match_features_bf(desc1, desc2)

# Get matched 2-D coordinates
pts1, pts2 = fd.extract_matched_points(kp1, kp2, matches[:50])
F, mask    = fd.compute_fundamental_matrix(pts1, pts2)
```

### 4 — Disparity map from a stereo pair

```python
from intelligent_scene_analysis_system.reconstruction_3d import Reconstruction3D

r3d = Reconstruction3D()
disparity, disparity_viz = r3d.compute_disparity_map(left_bgr, right_bgr)
# disparity     → raw 16-bit / float disparity values
# disparity_viz → normalised uint8 visualisation
```

### 5 — Deep learning classification

```python
from intelligent_scene_analysis_system.deep_learning import DeepLearningCV

dl = DeepLearningCV()         # auto-selects MPS / CUDA / CPU
model = dl.load_pretrained_resnet()
preds = dl.classify_image(model, rgb, top_k=5)

for p in preds:
    print(f"class {p['class_idx']:4d}  prob={p['probability']:.4f}")
```

### 6 — Video optical flow

```python
import cv2
from intelligent_scene_analysis_system.motion import MotionAnalyzer

ma  = MotionAnalyzer()
cap = cv2.VideoCapture("data/demo.mp4")
_, frame0 = cap.read()

ma.initialize_tracking_points(frame0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    curr_pts, prev_pts = ma.track_features(frame)
    vis = ma.draw_tracks(frame, prev_pts, curr_pts)
    cv2.imshow("tracks", vis)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 7 — Object detection metrics

```python
from intelligent_scene_analysis_system.detection import ObjectDetector

od = ObjectDetector()

# Format: [x, y, w, h]
pred_boxes = [[10, 20, 50, 60], [100, 150, 40, 40]]
gt_boxes   = [[12, 22, 48, 58], [102, 148, 42, 42]]

iou = od.compute_iou(pred_boxes[0], gt_boxes[0])   # float

precision, recall, f1 = od.compute_precision_recall(pred_boxes, gt_boxes, iou_threshold=0.5)
print(f"P={precision:.2f}  R={recall:.2f}  F1={f1:.2f}")
```

---

## Return type contracts

| Module | Output dtype | Notes |
|---|---|---|
| All spatial transforms | `uint8` | Clipped to [0, 255]. Exceptions: `normalize_intensity` returns `float32`. |
| `FrequencyDomain.fft_2d` | `complex128` | Centred spectrum; multiply by real masks then call `ifft_2d`. |
| `FrequencyDomain.magnitude_spectrum` | `float64` | Intended for display only; not suitable for filter arithmetic. |
| `FeatureDetector.*_features` | `tuple(list[KeyPoint], np.ndarray)` | Descriptor shape: `(N, 128)` for SIFT, `(N, 32)` for ORB. |
| `Reconstruction3D.triangulate_points` | `float64 (N, 3)` | World-space 3-D coordinates. |
| `DeepLearningCV.classify_image` | `list[dict]` | `[{'class_idx': int, 'probability': float}]`, length = `top_k`. |

---

## Thread safety

None of the classes is thread-safe by default. `MotionAnalyzer`, `BinaryOperations` (when using MOG2), and `GeometricTransforms` hold mutable state. Instantiate one object per thread in multi-threaded contexts.

---

## Versioning

The package version is read from `pyproject.toml` at build time via `importlib.metadata`:

```python
import intelligent_scene_analysis_system
print(intelligent_scene_analysis_system.__version__)  # e.g. '0.1.0'
```

The public API follows **semantic versioning** starting from `0.1.0`. Breaking changes will bump the minor version until v1.0.0 is declared stable.
