# 05 — Data Workflow

How data enters, transforms, and exits the system across all three pipeline modes.

---

## Overview

The system operates on three categories of input:

| Category | Format | Example |
|---|---|---|
| Still image | JPEG, PNG, BMP, TIFF | `data/sample.jpg` |
| Stereo image pair | Two JPEG/PNG files (left + right) | KITTI `image_02/` and `image_03/` |
| Video | MP4, AVI, any OpenCV-readable container | `data/car-detection.mp4` |

There is no database, no message queue, and no network I/O. All data lives on disk or in RAM as NumPy arrays.

---

## Mode 1: Single-image pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 0 — I/O                                                      │
│                                                                     │
│  File path (str/Path)                                               │
│      │                                                              │
│      └─► cv2.imread()  ────────────────►  ndarray uint8 (H,W,3)    │
│                                              BGR, disk-native       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│  STAGE 1 — Colour normalisation                                     │
│                                                                     │
│  BGR  ──► bgr_to_rgb()  ──────────────►  RGB uint8                  │
│       └─► rgb_to_grayscale()  ─────────► GRAY uint8                 │
│       └─► rgb_to_hsv()   (optional) ───► HSV uint8                  │
│       └─► normalize_intensity()  ──────► float32 [0,1]              │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│  STAGE 2 — Spatial filtering (operates on BGR or GRAY)              │
│                                                                     │
│  gaussian_blur()   ── smoothed BGR                                  │
│  bilateral_filter() ─ edge-preserving BGR                           │
│  median_filter()  ── salt&pepper suppression                        │
│  unsharp_masking() ─ edge-enhanced BGR                              │
└──────────────────────────────┬──────────────────────────────────────┘
               ┌───────────────┴────────────────────┐
               ▼                                    ▼
┌──────────────────────────┐  ┌─────────────────────────────────────┐
│  STAGE 3 — Edge branch   │  │  STAGE 3b — Frequency branch        │
│                          │  │                                     │
│  canny_edge() → (H,W)    │  │  fft_2d()  → complex (H,W)          │
│  sobel_edge() → gradients│  │  magnitude_spectrum() → float64     │
│  hough_lines_p() → segs  │  │  lowpass_filter() → uint8           │
│  hough_circles() → list  │  │  bandpass_filter() → uint8          │
│  ransac_line_fitting()   │  │  dct_2d() → float64                 │
└──────────────────────────┘  └─────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────── ┐
│  STAGE 4 — Binary / segmentation (on GRAY)                         │
│                                                                     │
│  otsu_threshold() → binary (H,W) uint8                             │
│  morphological_opening() → cleaned binary                          │
│  find_contours() → (contours, hierarchy)                           │
│  compute_moments(contour) → moments dict                           │
│  compute_centroid(moments) → (cx, cy)                              │
│  watershed_segmentation() → label map (H,W) int32                 │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
               ┌───────────────┴──────────────────────────┐
               ▼                                          ▼
┌───────────────────────────┐           ┌─────────────────────────────┐
│  STAGE 5 — Feature branch │           │  STAGE 5b — Deep learning   │
│                           │           │                             │
│  sift_features() →        │           │  load_pretrained_resnet()   │
│    (keypoints, desc)      │           │  → ResNet-50 eval mode      │
│  shi_tomasi_corners() →   │           │                             │
│    Nx2 float32            │           │  classify_image() →         │
│  harris_corner_detection()│           │    [{class_idx, probability}│
│    → float response map   │           │     × top_k]                │
└───────────────────────────┘           └─────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│  STAGE 6 — Result aggregation                                       │
│                                                                     │
│  Returns dict: {                                                    │
│    'original': RGB uint8,                                           │
│    'gray': GRAY uint8,                                              │
│    'filtered': Gaussian BGR,                                        │
│    'edges': binary edge map,                                        │
│    'binary': Otsu binary,                                           │
│    'magnitude_spectrum': float64 FFT magnitude                      │
│  }                                                                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Mode 2: Stereo reconstruction pipeline

```
Left image path ──► cv2.imread() ──► BGR_L
Right image path ──► cv2.imread() ──► BGR_R
                     │
          ┌──────────┤
          │          │
          ▼          ▼
     GRAY_L       GRAY_R
          │          │
          └──────── StereoBM ─────────────► disparity (H,W) int16
                                           disparity_viz (H,W) uint8
          │
          ├──► sift_features(GRAY_L) ──► (kp1, desc1)
          ├──► sift_features(GRAY_R) ──► (kp2, desc2)
          │
          └──► match_features_bf(desc1, desc2) ──► matches (sorted by dist)
                    │
                    └──► extract_matched_points(kp1, kp2, matches[:50])
                              ──► (pts1, pts2)  Nx2 float32
                                       │
                                       └──► compute_fundamental_matrix()
                                                 ──► (F 3×3, inlier_mask)

Returns: {disparity: viz, matches: list, fundamental_matrix: F}
```

### Optional 3-D point cloud extension

```
If camera intrinsics K are available:
  ├──► compute_essential_matrix(pts1, pts2, K)  → (E, mask)
  ├──► recover_pose(E, pts1, pts2, K)  → (R, t, mask)
  ├──► Build projection matrices P1 = K[I|0],  P2 = K[R|t]
  ├──► triangulate_points(pts1, pts2, P1, P2)  → (N,3) float64
  └──► create_point_cloud(points_3d, colors)   → dict
```

---

## Mode 3: Video / motion tracking pipeline

```
Video file
   │
   └──► cv2.VideoCapture(path)
              │
         Frame 0:
              └──► initialize_tracking_points()
                       └──► goodFeaturesToTrack → Nx1x2 points
                            stored in self.prev_gray, self.prev_points

         Frame N (loop):
              ├──► track_features(frame)
              │       └──► calcOpticalFlowPyrLK(prev, curr, prev_pts)
              │                 └──► (curr_pts, status, error)
              │                       filter by status==1
              │                       update self.prev_gray, self.prev_points
              │
              ├──► farneback_optical_flow(prev, curr)
              │       └──► calcOpticalFlowFarneback → flow (H,W,2)
              │                 optional: flow_to_hsv() for colour viz
              │
              └──► draw_tracks(frame, prev_pts, curr_pts)
                       └──► annotated frame for display / write
```

---

## Data shapes reference

| Data | NumPy shape | dtype | Notes |
|---|---|---|---|
| Colour image (BGR/RGB) | `(H, W, 3)` | `uint8` | H and W depend on source |
| Grayscale image | `(H, W)` | `uint8` | |
| Binary mask | `(H, W)` | `uint8` | 0 or 255 |
| FFT spectrum | `(H, W)` | `complex128` | Centred |
| Dense flow field | `(H, W, 2)` | `float32` | dx, dy per pixel |
| SIFT descriptors | `(N, 128)` | `float32` | N = number of keypoints |
| ORB descriptors | `(N, 32)` | `uint8` | Hamming distance matching |
| Keypoints array | `(N, 2)` | `float32` | (x, y) pixel coords |
| Disparity map | `(H, W)` | `int16` | Raw StereoBM output × 16 |
| 3-D points | `(N, 3)` | `float64` | World-space XYZ |
| Segmentation labels | `(H, W)` | `int32` | 0 = background, -1 = boundary |

---

## Where outputs go

The pipeline does **not** automatically save results. Callers are responsible for saving:

```python
from intelligent_scene_analysis_system.utils import save_image

results = pipeline.run_full_pipeline("data/sample.jpg")
save_image(results['edges'], "outputs/edges.png")
```

The `outputs/` directory is created at repo init but is otherwise empty and git-ignored.
