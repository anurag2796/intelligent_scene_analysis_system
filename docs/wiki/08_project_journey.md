# 08 — Project Journey

How this project evolved from a simple course assignment into a production-structured Python package.

---

## Phase 0 — Course origins (CSCI.631, RIT)

The project began as a collection of standalone Python scripts for the *Foundations of Computer Vision* graduate course (CSCI.631) at Rochester Institute of Technology. Each week covered a new topic:

| Week | Topic |
|---|---|
| 1 | Light, colour, and image data |
| 2 | Image formation and projective geometry |
| 3 | Linear and nonlinear filtering |
| 4 | Object detection, NMS, and evaluation metrics |
| 5 | Edge detection, Hough transform, and RANSAC |
| 6 | Binary images, morphological operations |
| 7 | Fourier transforms |
| 8 | Feature detection and matching |
| 9 | 3-D reconstruction and stereo vision |
| 10 | Motion analysis and optical flow |
| 11 | Deep learning with PyTorch |

Scripts were written independently for each topic — quick, self-contained, and with no shared structure.

---

## Phase 1 — Monolith consolidation: `modules/`

After completing all 11 topics, the scripts were merged into a single flat directory called `modules/`:

```
modules/
├── preprocessing.py
├── filtering.py
├── geometry.py
├── detection.py
├── edges.py
├── binary_ops.py
├── frequency.py
├── features.py
├── reconstruction_3d.py
├── motion.py
├── deep_learning.py
├── utils.py
└── main_pipeline.py   ← orchestrator script
```

`main_pipeline.py` introduced the `ComputerVisionPipeline` class, which instantiated one object per module and wired them together into three demo pipelines: single-image, stereo reconstruction, and video motion tracking. This was the first time the modules were treated as a coherent system rather than isolated scripts.

At this stage the project was also **verified** — unit tests were written to confirm that each module's core methods produced output of the correct shape and dtype. Bugs discovered during this verification phase:
- `EdgeDetector` was missing the `sobel_edges` alias method
- `ObjectDetector` was missing `apply_nms` and `calculate_iou` aliases required by tests
- `GeometricTransforms` was missing the `rotate` alias

---

## Phase 2 — Production refactor: `src/` layout

The flat `modules/` layout was refactored to a proper Python package following PEP 517/518/660 best practices. This was motivated by several goals:

1. **Installability**: The package could now be installed with `pip install -e .` and imported from anywhere — not just from the repo root.
2. **Namespace isolation**: The `src/` layout prevents the uninstalled source tree from shadowing the installed package during testing.
3. **Tooling integration**: `pyproject.toml` centralised all configuration for build, formatting, linting, and testing.

**Key changes made**:

```
intelligent_scene_analysis_system/   ← repository root
├── src/
│   └── intelligent_scene_analysis_system/   ← package (was `modules/`)
│       ├── __init__.py                       ← NEW: version discovery
│       └── [all 12 module files]
├── scripts/
│   └── run_pipeline.py                       ← was `main_pipeline.py`
├── tests/
│   ├── conftest.py                           ← NEW: synthetic fixtures
│   └── test_preprocessing.py                ← NEW: pytest-based tests
├── .gitignore                                ← NEW
├── .pre-commit-config.yaml                   ← NEW: black + isort + flake8
└── pyproject.toml                            ← NEW: replaces requirements.txt
```

**`conftest.py` design**: The test fixtures were deliberately written without disk I/O — they generate synthetic images (a white circle on a grey background) entirely in NumPy. This keeps the test suite fast, hermetic, and CI-friendly regardless of whether any real dataset is present.

---

## Phase 3 — Documentation (February 2026, current state)

With all modules stable and tested, the focus shifted to long-term maintainability. This wiki was written as part of a comprehensive documentation sprint:

- `docs/wiki/` created with 9 Markdown documents covering architecture, code reference, API, configuration, data flow, known challenges, troubleshooting, and project history.
- `scripts/export_for_notebooklm.py` created to enable AI-assisted exploration of the entire codebase via NotebookLM.
- `readme.md` in the repo root identified as needing cleanup (it currently contains a Python script that generates documentation rather than documentation itself).

---

## What changed and why

| Decision | Reason |
|---|---|
| `modules/` → `src/` layout | Follows Python packaging best practices; enables installable package |
| `main_pipeline.py` → `scripts/run_pipeline.py` | Scripts belong in `scripts/` by convention, not in the package root |
| `requirements.txt` → `pyproject.toml` | Single source of truth; PEP 517/518 instead of ad-hoc pip |
| Added `__init__.py` with version discovery | Enables `intelligent_scene_analysis_system.__version__` |
| Added `conftest.py` with synthetic fixtures | Keeps test suite CI-hermetic |
| `pretrained=True` kept (not yet fixed) | Backward-compatible; warning only; fix deferred |

---

## Remaining evolution

The project reached a stable, well-structured state during the February 2026 refactor. The main known gap is that `scripts/run_pipeline.py` still imports from the old `modules.*` namespace — this is the single most impactful fix remaining before the `isas-run` entrypoint becomes fully functional.

Future work discussed in the course context includes:
- YOLO / Mask R-CNN integration
- Visual SLAM implementation
- Real-time webcam processing loop
- Multi-object tracking with re-identification
- Scene understanding with Vision Transformers
