# 01 — System Architecture

## Overview

The system is a **modular, single-process Python library** with no web server, no database, and no inter-process messaging. Every operation is a pure function or method call on a class instance. The design philosophy is clarity over cleverness: one file per computer-vision topic, one class per file, named to mirror the academic topic it implements.

```
intelligent_scene_analysis_system/
├── src/
│   └── intelligent_scene_analysis_system/   ← installable Python package
│       ├── __init__.py                       ← exposes __version__ only
│       ├── preprocessing.py   (ImagePreprocessor)
│       ├── filtering.py       (ImageFilter)
│       ├── geometry.py        (GeometricTransforms)
│       ├── detection.py       (ObjectDetector)
│       ├── edges.py           (EdgeDetector)
│       ├── binary_ops.py      (BinaryOperations)
│       ├── frequency.py       (FrequencyDomain)
│       ├── features.py        (FeatureDetector)
│       ├── reconstruction_3d.py (Reconstruction3D)
│       ├── motion.py          (MotionAnalyzer)
│       ├── deep_learning.py   (DeepLearningCV, SimpleCNN)
│       └── utils.py           (standalone helper functions)
├── scripts/
│   └── run_pipeline.py        ← ComputerVisionPipeline orchestrator
├── tests/
│   ├── conftest.py            ← shared synthetic fixtures
│   └── test_preprocessing.py
├── configs/                   ← (empty, intended for YAML configs)
├── data/                      ← user-supplied images / video
├── outputs/                   ← results written by pipeline
└── pyproject.toml
```

---

## Component layers

```
┌──────────────────────────────────────────────────────────────────┐
│               ORCHESTRATION LAYER                                │
│  scripts/run_pipeline.py  →  ComputerVisionPipeline              │
│  (instantiates all domain classes, routes data between them)     │
└────────────────────┬─────────────────────────────────────────────┘
                     │ calls
         ┌───────────▼──────────────────────────────────┐
         │           DOMAIN MODULE LAYER                 │
         │                                               │
         │  preprocessing ──► filtering ──► edges        │
         │       │                │           │          │
         │       ▼                ▼           ▼          │
         │  geometry        binary_ops    features       │
         │       │                │           │          │
         │       ▼                ▼           ▼          │
         │  detection       frequency    motion          │
         │                              │                │
         │                        reconstruction_3d      │
         │                              │                │
         │                        deep_learning          │
         └───────────────────────────────────────────────┘
                     │ wraps
         ┌───────────▼──────────────────────────────────┐
         │           THIRD-PARTY LIBRARY LAYER          │
         │  OpenCV · NumPy · SciPy · scikit-image        │
         │  PyTorch · TorchVision · scikit-learn         │
         └───────────────────────────────────────────────┘
```

---

## Core components

### `ComputerVisionPipeline` (`scripts/run_pipeline.py`)

The single top-level **orchestrator**. On construction it creates one instance of every domain class. It exposes three pipelines:

| Method | Input | What it does |
|---|---|---|
| `run_full_pipeline(image_path)` | JPEG/PNG path | Preprocessing → filtering → edges → binary ops → FFT → features → deep-learning classification |
| `run_stereo_pipeline(left, right)` | Two image paths | Disparity map → SIFT matching → fundamental matrix |
| `run_motion_tracking_pipeline(video_path)` | MP4/AVI path | Frame-by-frame Lucas-Kanade tracking + Farneback dense flow |

> **Note**: `run_pipeline.py` currently imports from `modules.*` (the pre-refactor path). Until fixed, it must be run from the repo root after adjusting `PYTHONPATH`. See [Known Challenges](06_current_challenges.md).

---

### Domain modules

| Module | Class | Core dependency | CV Topic |
|---|---|---|---|
| `preprocessing.py` | `ImagePreprocessor` | OpenCV | Colour spaces, gamma correction |
| `filtering.py` | `ImageFilter` | OpenCV, SciPy | Linear & nonlinear filters |
| `geometry.py` | `GeometricTransforms` | OpenCV | Homography, camera calibration |
| `detection.py` | `ObjectDetector` | OpenCV, NumPy | Template match, NMS, IoU |
| `edges.py` | `EdgeDetector` | OpenCV, scikit-learn | Canny, Sobel, Hough, RANSAC |
| `binary_ops.py` | `BinaryOperations` | OpenCV | Morphology, segmentation, moments |
| `frequency.py` | `FrequencyDomain` | NumPy, SciPy | 2-D FFT, DCT, frequency filtering |
| `features.py` | `FeatureDetector` | OpenCV | SIFT, ORB, FAST, BF/FLANN matching |
| `reconstruction_3d.py` | `Reconstruction3D` | OpenCV | Stereo, triangulation, PnP |
| `motion.py` | `MotionAnalyzer` | OpenCV | Lucas-Kanade, Farneback, CAMShift |
| `deep_learning.py` | `DeepLearningCV`, `SimpleCNN` | PyTorch, TorchVision | ResNet-50, VGG-16, DeepLabV3, Faster-RCNN |
| `utils.py` | *(functions)* | OpenCV, Matplotlib | Visualisation helpers |

---

## Three pipeline modes

### Mode 1 — Single image

```
Image file
   │
   ▼ ImagePreprocessor.load_image()
BGR ndarray
   │─► bgr_to_rgb() ──► ImageFilter.gaussian_blur()  bilateral_filter()
   │                                                         │
   │─► rgb_to_grayscale()                                    │
         │                                                   │
         ├──► EdgeDetector.canny_edge()                      │
         │         └──► hough_lines_p()  hough_circles()     │
         │                                                   │
         ├──► BinaryOperations.otsu_threshold()              │
         │         └──► morphological_opening()              │
         │               └──► find_contours()                │
         │                     └──► compute_moments()        │
         │                                                   │
         ├──► FrequencyDomain.fft_2d()                       │
         │         └──► magnitude_spectrum()                 │
         │               └──► lowpass_filter()               │
         │                                                   │
         ├──► FeatureDetector.sift_features()                │
         │         └──► shi_tomasi_corners()                 │
         │                                                   │
         ├──► ObjectDetector.threshold_detection()           │
         │                                                   │
         └──► DeepLearningCV.load_pretrained_resnet()
                   └──► classify_image()  → top-3 predictions
```

### Mode 2 — Stereo reconstruction

```
Left image + Right image
   │
   ├──► Reconstruction3D.compute_disparity_map()  (StereoBM)
   │
   ├──► FeatureDetector.sift_features() on both views
   │         └──► match_features_bf()
   │               └──► extract_matched_points()
   │                     └──► compute_fundamental_matrix()
   │
   └──► Returns: {disparity_viz, matches, fundamental_matrix}
```

### Mode 3 — Motion tracking (video)

```
Video file
   │
   ├──► Frame 0: MotionAnalyzer.initialize_tracking_points()
   │
   └──► Per frame:
         ├──► MotionAnalyzer.track_features()     (LK sparse flow)
         ├──► MotionAnalyzer.farneback_optical_flow()  (dense)
         └──► MotionAnalyzer.draw_tracks()
```

---

## Key design decisions

1. **One class per topic**: Makes it trivial to test each CV concept in isolation (just instantiate the class and call a method).
2. **Stateless methods where possible**: Most methods are pure transforms on NumPy arrays. The few stateful classes (`MotionAnalyzer`, `BinaryOperations`, `GeometricTransforms`) hold only configuration, not image data between calls.
3. **No custom I/O abstraction**: Input/output is raw file paths and NumPy arrays — the lowest-common-denominator contract that any caller can satisfy.
4. **Device auto-detection**: `DeepLearningCV.__init__` probes for Apple MPS → CUDA → CPU in priority order so the same code runs on a MacBook and a Linux GPU server.
5. **`src/` layout**: The package lives under `src/` so that an un-installed clone cannot accidentally shadow the installed version during tests.
