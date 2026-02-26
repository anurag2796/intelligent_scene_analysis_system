# Intelligent Scene Analysis System — Wiki

> **Package**: `intelligent-scene-analysis-system` v0.1.0  
> **Course**: CSCI.631 — Foundations of Computer Vision, Rochester Institute of Technology  
> **Python**: ≥ 3.10  
> **Last updated**: February 2026

---

## What this project is

A production-structured Python package that implements the **complete 11-topic curriculum** of RIT's graduate computer vision course in a single cohesive pipeline. Every algorithm — from basic colour-space conversions through deep neural network inference — lives in its own well-tested module under `src/intelligent_scene_analysis_system/`. The modules plug into an **orchestrating pipeline** (`scripts/run_pipeline.py`) that can process still images, stereo pairs, or live video with a single call.

---

## System state (February 2026)

| Dimension | Status |
|---|---|
| Package layout | ✅ `src/` layout, editable install via `pip install -e .` |
| Modules | ✅ 12 modules, all passing smoke tests |
| Test suite | ✅ `pytest` with synthetic fixtures; CI-hermetic (no real images needed) |
| Pre-commit hooks | ✅ `black`, `isort`, `flake8`, `flake8-bugbear` |
| Deep learning backend | ✅ Auto-selects Apple MPS → CUDA → CPU |
| API / web server | ❌ Not implemented (pure Python library) |
| Trained weights / datasets | ⚠️ Uses pretrained ImageNet weights; KITTI dataset required for stereo demos |
| `scripts/run_pipeline.py` imports | ⚠️ Still imports from `modules.*` (legacy path) — see [Known Challenges](06_current_challenges.md) |

---

## Quick start

```bash
# 1. Clone & enter the repo
git clone <your-remote-url>
cd intelligent_scene_analysis_system

# 2. Create a virtual environment (Python 3.10+)
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the package and dev extras
pip install -e ".[dev]"

# 4. Verify the install
python -c "import intelligent_scene_analysis_system; print(intelligent_scene_analysis_system.__version__)"

# 5. Run tests
pytest

# 6. Run the demo pipeline (update image path as needed)
python scripts/run_pipeline.py
```

---

## Wiki Table of Contents

| # | Document | What it covers |
|---|---|---|
| 01 | [Architecture](01_architecture.md) | High-level design, module dependency graph, data flows |
| 02 | [Code Reference](02_code_reference.md) | Class-by-class function catalogue with signatures |
| 03 | [API Reference](03_api_reference.md) | Public surface, type contracts, usage examples |
| 04 | [Configuration](04_configuration.md) | `pyproject.toml`, environment variables, dev tooling |
| 05 | [Data Workflow](05_data_workflow.md) | End-to-end data journey through each pipeline mode |
| 06 | [Current Challenges](06_current_challenges.md) | Known bugs, technical debt, open TODOs |
| 07 | [Troubleshooting](07_troubleshooting.md) | Common errors and their fixes |
| 08 | [Project Journey](08_project_journey.md) | How the codebase evolved over time |

---

## Technology at a glance

```
Core vision  : OpenCV 4.8+, scikit-image 0.21+
Numerics     : NumPy 1.24+, SciPy 1.11+
Deep learning: PyTorch 2.1+, TorchVision 0.16+
ML utilities : scikit-learn 1.3+
Build        : setuptools 68+, pyproject.toml (PEP 517/518/660)
Quality      : black, isort, flake8, pre-commit, pytest, pytest-cov
```
