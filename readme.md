# Intelligent Scene Analysis and Reconstruction System

A sophisticated Python package implementing the foundations of computer vision (RIT CSCI.631). 

This project demonstrates a cohesive, production-structured pipeline covering:
- **Image preprocessing and filtering** (linear, non-linear, frequency domain)
- **Geometric transformations and camera calibration**
- **Feature detection and matching** (Harris, FAST, SIFT, ORB)
- **Classical object and edge detection** (Hough transform, RANSAC, Template matching)
- **3D reconstruction and stereo vision**
- **Motion tracking and optical flow**
- **Deep learning integration** (PyTorch + TorchVision)

---

## 📚 Project Documentation (Wiki)

Comprehensive documentation for this project has been compiled into the **Project Wiki**.

Please start with the [Wiki README](docs/wiki/README.md) for a full table of contents, or jump straight to a topic:

| Document | Area |
|---|---|
| [Architecture](docs/wiki/01_architecture.md) | High-level system design, data flows, and module dependency graph |
| [Code Reference](docs/wiki/02_code_reference.md) | Class-by-class function catalogue with signatures |
| [API Reference](docs/wiki/03_api_reference.md) | Public library surface, type contracts, and copy-pasteable usage examples |
| [Configuration](docs/wiki/04_configuration.md) | Project tooling and environment configuration |
| [Data Workflow](docs/wiki/05_data_workflow.md) | End-to-end data journey through all three pipeline modes |
| [Current Challenges](docs/wiki/06_current_challenges.md) | Known bugs, open TODOs, and architectural limitations |
| [Troubleshooting](docs/wiki/07_troubleshooting.md) | Common environment and setup errors, with exact fixes |
| [Project Journey](docs/wiki/08_project_journey.md) | How the codebase evolved from scripts into an installable Python package |

---

## 🚀 Quick Start

```bash
# 1. Clone & enter the repo
git clone <your-remote-url>
cd intelligent_scene_analysis_system

# 2. Create a virtual environment (Python 3.10+)
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the package and dev extras
pip install -e ".[dev]"

# 4. Run the CI-hermetic test suite
pytest
```

For full usage commands, stereo image processing, and video optical flow tracking, see the [API Reference](docs/wiki/03_api_reference.md).

---

## 🤖 NotebookLM Integration

An export script exists to bundle the entire repository into a single, context-rich text file for LLM ingestion (like Google's NotebookLM).

```bash
# Generates notebooklm_source.txt in the repository root
python scripts/export_for_notebooklm.py
```
