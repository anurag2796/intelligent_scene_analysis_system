# 06 — Current Challenges

Honest documentation of known bugs, architectural debt, and open TODOs discovered during the February 2026 codebase audit.

---

## 🔴 Critical bugs

### 1. `run_pipeline.py` uses stale import paths

**File**: `scripts/run_pipeline.py`, lines 16–26  
**Symptom**: `ModuleNotFoundError: No module named 'modules'`

```python
# Current (broken outside repo root with PYTHONPATH hack):
from modules.preprocessing import ImagePreprocessor
from modules.filtering import ImageFilter
# ... all 10 module imports use `modules.*`
```

**Root cause**: The project was refactored from a flat `modules/` directory to a `src/` layout. `run_pipeline.py` was not updated to use the new package path.

**Fix required**:
```python
# Replace all `from modules.X import Y` with:
from intelligent_scene_analysis_system.preprocessing import ImagePreprocessor
from intelligent_scene_analysis_system.filtering import ImageFilter
# ... etc
```

**Impact**: `isas-run` entrypoint is also broken for the same reason.

---

### 2. `pretrained=True` deprecation warnings in `deep_learning.py`

**File**: `src/intelligent_scene_analysis_system/deep_learning.py`, lines 35, 48, 92, 118  
**Symptom**: `UserWarning: The parameter 'pretrained' is deprecated...`

```python
# Current (deprecated since TorchVision 0.13):
model = models.resnet50(pretrained=True)
model = models.vgg16(pretrained=True)
model = models.segmentation.deeplabv3_resnet50(pretrained=True)
model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
```

**Fix required**:
```python
# New API (TorchVision ≥ 0.13):
from torchvision.models import ResNet50_Weights
model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
```

---

### 3. `readme.md` contains Python code, not Markdown

**File**: `readme.md` in repo root  
**Symptom**: The file starts with `readme_content = """# Computer Vision Project` — it is a Python script that generates a README, not the README itself. GitHub renders it as raw Python.

**Fix required**: Replace the file with clean Markdown content or run the script and commit the output.

---

## 🟡 Architectural debt

### 4. No `__main__.py` despite entrypoint declaration

`pyproject.toml` declares:
```toml
isas-run = "intelligent_scene_analysis_system.__main__:main"
```
But `src/intelligent_scene_analysis_system/__main__.py` does not exist. Running `isas-run` fails with `ModuleNotFoundError`.

---

### 5. `configs/` directory is empty

The directory was created during the refactor but no YAML/TOML config files were ever placed inside. Pipeline hyperparameters (e.g. Canny thresholds, SIFT parameters, StereoBM settings) are all hardcoded as Python defaults in each module's methods. A `configs/pipeline.yaml` would make the system configurable without code changes.

---

### 6. `SimpleCNN` dimension mismatch for non-224px inputs

**File**: `deep_learning.py`, line 218  
```python
self.fc1 = nn.Linear(128 * 28 * 28, 512)
```
This hardcodes the feature map size after three max-pool layers on a 224×224 input. If `DeepLearningCV.transform` is ever changed to a different resize, `SimpleCNN.forward()` will raise a runtime shape error.

**Fix**: Replace with `nn.AdaptiveAvgPool2d((1, 1))` before the FC layers.

---

### 7. `MotionAnalyzer.track_features()` loses points monotonically

The tracker keeps only "good" points (where `status == 1`) each frame. There is no mechanism to re-seed tracking points when the count drops below a useful threshold. Long videos will eventually track zero points.

**Fix**: Add a re-initialization trigger when `len(good_curr) < threshold`.

---

### 8. `BinaryOperations.background_subtraction_mog2` is instance-stateful

The MOG2 background model persists in `self.bg_subtractor`. If the same `BinaryOperations` instance is reused across different video streams, the background model from the first stream contaminates the second.

---

### 9. Deep learning models loaded fresh on every `classify_image` call inside pipeline

`run_pipeline.py` calls `self.dl_cv.load_pretrained_resnet()` inside `run_full_pipeline()`. This downloads/loads ~100 MB of weights every invocation. Models should be cached post-load.

---

## 🟢 Open TODOs (from code comments and pipeline)

| Location | Comment | Priority |
|---|---|---|
| `run_pipeline.py`, line 230 | Single-image demo is commented out | Low |
| `run_pipeline.py`, line 246 | Stereo pipeline is commented out | Low |
| `utils.py`, `download_sample_data()` | Only prints instructions; no actual download | Medium |
| `__init__.py` | `__all__` is empty — no public API explicitly exported | Low |
| `tests/` | Only `test_preprocessing.py` exists; 10 modules untested | High |

---

## 🔵 Performance observations

| Concern | Detail |
|---|---|
| Faster R-CNN loads on every call | ~200 MB model instantiated in `detect_objects_faster_rcnn(); no caching |
| DeepLabV3 same issue | ~160 MB model, no caching |
| `StereoBM` accuracy | Simple block-matching produces noisy disparity; `SGBM` is available but not used in the default stereo pipeline |
| FFT `remove_periodic_noise` bug | Attempts to `cv2.circle` on a complex NumPy array — this silently fails or raises TypeError depending on NumPy version |
| `frequency.py` notch filter | Line 154: `cv2.circle(fft, ...)` — `fft` is a complex array, not uint8; this call is a bug |
