# 04 — Configuration

All project configuration lives in a single file: **`pyproject.toml`** in the repository root. There are no YAML config files, no `.env` files, and no runtime configuration classes beyond `DeepLearningCV`'s device auto-detection.

---

## `pyproject.toml` — annotated

### Build system

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"
```

PEP 517/518 compliant. Requires setuptools ≥ 68 for `src/` layout support.

---

### Project metadata

```toml
[project]
name = "intelligent-scene-analysis-system"
version = "0.1.0"
description = "Computer vision pipeline for multi-stage scene analysis."
readme = "readme.md"
license = { text = "MIT" }
requires-python = ">=3.10"
```

The package name on PyPI / local install is `intelligent-scene-analysis-system`; the importable module name is `intelligent_scene_analysis_system`.

---

### Runtime dependencies

```toml
dependencies = [
    "numpy>=1.24",
    "opencv-python>=4.8",
    "opencv-contrib-python>=4.8",   # required for SIFT, SURF extras
    "scipy>=1.11",
    "scikit-image>=0.21",
    "torch>=2.1",
    "torchvision>=0.16",
    "Pillow>=10.0",
    "scikit-learn>=1.3",            # RANSACRegressor in edges.py
    "tqdm>=4.65",
    "matplotlib>=3.7",
]
```

> **SIFT note**: Both `opencv-python` and `opencv-contrib-python` must be installed. Installing only `opencv-python` will cause `cv2.SIFT_create()` to fail with `AttributeError`.

---

### Dev / optional dependencies

```toml
[project.optional-dependencies]
dev = [
    "pytest>=7.4",
    "pytest-cov>=4.1",
    "black>=23.9",
    "isort>=5.12",
    "flake8>=6.1",
    "flake8-bugbear>=23.9",
    "pre-commit>=3.5",
]
```

Install with: `pip install -e ".[dev]"`

---

### Console entrypoint

```toml
[project.scripts]
isas-run = "intelligent_scene_analysis_system.__main__:main"
```

After install, `isas-run` is available on the PATH. Currently this entrypoint's target (`__main__.py`) has not been created — calling `isas-run` will fail until `src/intelligent_scene_analysis_system/__main__.py` is added.

---

### Package discovery

```toml
[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-dir]
"" = "src"
```

Tells setuptools to look in `src/` for packages, which is what makes the `src/` layout work.

---

### Code style — Black

```toml
[tool.black]
line-length = 100
target-version = ["py310", "py311", "py312"]
```

Run manually: `black .`  
Run automatically: pre-commit hook triggers on `git commit`.

---

### Import sorting — isort

```toml
[tool.isort]
profile = "black"    # compatible with Black's import formatting
line_length = 100
src_paths = ["src", "tests"]
```

Run manually: `isort .`

---

### Test runner — pytest

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q --tb=short"
```

Run tests: `pytest`  
With coverage: `pytest --cov=intelligent_scene_analysis_system --cov-report=term-missing`

---

### Coverage

```toml
[tool.coverage.run]
source = ["src"]
omit = ["*/__main__.py", "*/conftest.py"]

[tool.coverage.report]
show_missing = true
```

---

## Pre-commit hooks (`.pre-commit-config.yaml`)

```yaml
# Truncated — see the file for full config
repos:
  - repo: https://github.com/psf/black
  - repo: https://github.com/PyCQA/isort
  - repo: https://github.com/PyCQA/flake8
```

Install hooks: `pre-commit install`  
Run manually on all files: `pre-commit run --all-files`

---

## Runtime configuration

The only runtime-configurable component is `DeepLearningCV`:

```python
# Explicit device:
dl = DeepLearningCV(device=torch.device("cpu"))

# Auto-detect (default):
dl = DeepLearningCV()
# Priority: Apple MPS  →  NVIDIA CUDA  →  CPU
```

---

## Environment variables

No custom environment variables are currently read. Standard Python / PyTorch environment variables apply:

| Variable | Effect |
|---|---|
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | Falls back CPU ops not yet MPS-supported |
| `CUDA_VISIBLE_DEVICES` | Restrict which GPUs PyTorch can see |
| `OMP_NUM_THREADS` | OpenMP thread count for NumPy/OpenCV |

---

## Dependency install troubleshooting

```bash
# If SIFT raises AttributeError:
pip uninstall opencv-python opencv-contrib-python
pip install "opencv-contrib-python>=4.8"

# If torch MPS errors on Apple Silicon:
export PYTORCH_ENABLE_MPS_FALLBACK=1
python scripts/run_pipeline.py

# Pin all versions for reproducibility:
pip install -e ".[dev]"
pip freeze > requirements-lock.txt
```
