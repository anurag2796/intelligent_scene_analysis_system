
# Create comprehensive README
readme_content = """# Computer Vision Project - CSCI.631
## Intelligent Scene Analysis and Reconstruction System

A comprehensive Python project implementing **all topics** from the Foundations of Computer Vision course (CSCI.631) at RIT.

---

## 📋 Project Overview

This project demonstrates mastery of computer vision fundamentals by implementing a complete pipeline that covers:

- **Image preprocessing and color space manipulation**
- **Linear and nonlinear filtering techniques**
- **Geometric transformations and camera calibration**
- **Object detection with template matching and NMS**
- **Edge detection with Hough Transform and RANSAC**
- **Binary image processing and morphological operations**
- **Frequency domain analysis with Fourier transforms**
- **Feature detection and matching (SIFT, Harris, FAST)**
- **3D reconstruction from stereo images**
- **Motion analysis and optical flow**
- **Deep learning integration with PyTorch**

---

## 🗂️ Project Structure

```
computer_vision_project/
├── preprocessing.py        # Topic 1: Light, Color, Image Data
├── filtering.py           # Topic 3: Linear/Nonlinear Filtering
├── geometry.py            # Topic 2: Camera Calibration, Homography
├── detection.py           # Topic 4: Object Detection, NMS, Metrics
├── edges.py               # Topic 5: Edge Detection, Hough, RANSAC
├── binary_ops.py          # Topic 6: Morphology, Segmentation
├── frequency.py           # Topic 7: Fourier Transforms
├── features.py            # Topic 8: Feature Detection, Matching
├── reconstruction_3d.py   # Topic 9: 3D Reconstruction, Stereo
├── motion.py              # Topic 10: Optical Flow, Tracking
├── deep_learning.py       # Topic 11: PyTorch Integration
├── main_pipeline.py       # Main execution script
├── utils.py               # Helper functions
└── requirements.txt       # Dependencies
```

---

## 🚀 Getting Started

### 1. Installation

```bash
# Clone or download the project
cd computer_vision_project

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

**Recommended: KITTI Vision Benchmark Suite**

- **URL**: http://www.cvlibs.net/datasets/kitti/
- **Download**: Raw Data (synced+rectified) - any category
- **Extract to**: `./data/kitti/`

**Why KITTI?**
- Contains stereo image pairs
- Includes camera calibration data
- Has ground truth annotations
- Perfect for 3D reconstruction and tracking

**Alternative Datasets:**
- **COCO**: https://cocodataset.org/ (object detection)
- **TUM RGB-D**: https://vision.in.tum.de/data/datasets/rgbd-dataset (depth)
- **Middlebury Stereo**: https://vision.middlebury.edu/stereo/data/ (stereo)

**Quick Test:**
- Use any image from your computer
- Place at: `./data/sample_image.jpg`

### 3. Run the Pipeline

```bash
# Run full demonstration
python main_pipeline.py
```

---

## 📚 Topics Covered

### Topic 1: Light, Color, and Image Data
**Module**: `preprocessing.py`

- Image loading and format conversion
- Color space transformations (RGB, HSV, Grayscale)
- Intensity normalization
- Histogram equalization
- Gamma correction

### Topic 2: Image Formation & Projective Geometry
**Module**: `geometry.py`

- Homography estimation
- Panorama stitching
- Camera calibration
- Lens distortion correction
- Perspective and affine transformations

### Topic 3: Linear and Nonlinear Filtering
**Module**: `filtering.py`

- Gaussian blur (linear)
- Box filter (linear)
- Median filter (nonlinear)
- Bilateral filter (edge-preserving)
- Unsharp masking
- Custom convolution kernels

### Topic 4: Object Detection
**Module**: `detection.py`

- Template matching
- Thresholding-based detection
- Non-maximal suppression (NMS)
- Intersection over Union (IoU) calculation
- Precision, Recall, F1-Score metrics

### Topic 5: Edge Detection
**Module**: `edges.py`

- Canny edge detection
- Sobel operator
- Laplacian operator
- Hough Transform (lines and circles)
- RANSAC for robust fitting

### Topic 6: Binary Image Operations
**Module**: `binary_ops.py`

- Binary thresholding (Otsu's method)
- Morphological operations (erosion, dilation, opening, closing)
- Contour detection
- Image moments and centroids
- Watershed segmentation
- Background subtraction

### Topic 7: Fourier Transforms
**Module**: `frequency.py`

- 2D Fast Fourier Transform (FFT)
- Magnitude and phase spectrum
- Frequency domain filtering (lowpass, highpass, bandpass)
- Gaussian filter in frequency domain
- Periodic noise removal
- Discrete Cosine Transform (DCT)

### Topic 8: Feature Detection and Matching
**Module**: `features.py`

- Harris corner detection
- Shi-Tomasi corners
- FAST corner detector
- SIFT features
- ORB features
- Feature matching (Brute Force, FLANN)
- Fundamental and essential matrix estimation
- Laplacian of Gaussian (LoG)

### Topic 9: 3D Reconstruction
**Module**: `reconstruction_3d.py`

- Camera pose recovery
- Point triangulation
- Stereo rectification
- Disparity map computation (BM, SGBM)
- Depth map generation
- 3D point cloud creation
- Perspective-n-Point (PnP) pose estimation
- Reprojection error calculation

### Topic 10: Motion and Optical Flow
**Module**: `motion.py`

- Lucas-Kanade optical flow (sparse)
- Farneback optical flow (dense)
- Optical flow visualization
- Feature tracking across frames
- Motion magnitude computation
- CAMShift and MeanShift tracking

### Topic 11: Deep Learning with PyTorch
**Module**: `deep_learning.py`

- Pre-trained ResNet-50 classification
- Pre-trained VGG-16 features
- DeepLabV3 semantic segmentation
- Faster R-CNN object detection
- Feature extraction from CNN layers
- Fine-tuning on custom datasets
- Custom CNN architecture

---

## 💻 Usage Examples

### Example 1: Full Pipeline on Single Image

```python
from main_pipeline import ComputerVisionPipeline

# Initialize pipeline
pipeline = ComputerVisionPipeline()

# Run complete demonstration
results = pipeline.run_full_pipeline("data/sample_image.jpg")

# Access results
original = results['original']
edges = results['edges']
binary = results['binary']
```

### Example 2: 3D Reconstruction from Stereo Pair

```python
# Run stereo reconstruction
stereo_results = pipeline.run_stereo_pipeline(
    "data/2011_09_26_drive_0005_sync/image_02/data/0000000000.png",    # left image
    "data/2011_09_26_drive_0005_sync/image_03/data/0000000000.png"     # right image
)

disparity = stereo_results['disparity']
```

### Example 3: Motion Tracking on Video

```python
# Track motion in video
pipeline.run_motion_tracking_pipeline("data/sample_video.mp4")
```

### Example 4: Individual Module Usage

```python
from modules.edges import EdgeDetector
from modules.features import FeatureDetector
import cv2

# Edge detection
edge_det = EdgeDetector()
image = cv2.imread("image.jpg")
edges = edge_det.canny_edge(image)
lines = edge_det.hough_lines_p(edges)

# Feature detection
feat_det = FeatureDetector()
keypoints, descriptors = feat_det.sift_features(image)
```

---

## 📊 Project Capabilities

### What This Project Can Do:

✅ **Process images** with various filters and transformations
✅ **Detect objects** using classical and deep learning methods
✅ **Reconstruct 3D scenes** from stereo images
✅ **Track motion** in video sequences
✅ **Extract and match features** across images
✅ **Perform frequency domain analysis**
✅ **Apply morphological operations** for image segmentation
✅ **Integrate deep learning** for advanced tasks
✅ **Compute evaluation metrics** (IoU, precision, recall)
✅ **Calibrate cameras** and correct distortions

---

## 🎯 Evaluation Metrics

The project includes comprehensive evaluation capabilities:

- **Detection Performance**: Precision, Recall, F1-Score, IoU
- **3D Reconstruction**: Reprojection error
- **Feature Matching**: Inlier ratio with RANSAC
- **Optical Flow**: Flow magnitude and direction
- **Classification**: Top-K accuracy from neural networks

---

## 🔧 Requirements

- Python 3.8+
- OpenCV 4.8+
- NumPy
- SciPy
- PyTorch 2.0+
- TorchVision
- Matplotlib
- scikit-image
- scikit-learn

See `requirements.txt` for complete list with versions.

---

## 📝 Implementation Notes

### Device Optimization
The deep learning module automatically detects and uses:
- **Apple Silicon (M1/M2/M3/M4)**: MPS backend
- **NVIDIA GPUs**: CUDA backend
- **CPU**: Fallback for compatibility

### Modular Design
Each topic is implemented as a standalone module, making it easy to:
- Test individual components
- Extend functionality
- Reuse code in other projects

### Performance Considerations
- Uses optimized OpenCV functions
- GPU acceleration for deep learning
- Efficient numpy operations

---

## 🎓 Course Alignment

This project directly maps to CSCI.631 course topics:

| Week | Course Topic | Implementation Module |
|------|--------------|----------------------|
| 1 | Light, Color, Image Data | preprocessing.py |
| 2 | Image Formation, Calibration | geometry.py |
| 3 | Linear/Nonlinear Filtering | filtering.py |
| 4 | Object Detection, NMS, Metrics | detection.py |
| 5 | Edge Detection, Hough, RANSAC | edges.py |
| 6 | Binary Images, Morphology | binary_ops.py |
| 7 | Fourier Transforms | frequency.py |
| 8 | Feature Detection, Matching | features.py |
| 9 | 3D Reconstruction, Stereo | reconstruction_3d.py |
| 10 | Motion, Optical Flow | motion.py |
| 11 | Deep Learning (PyTorch) | deep_learning.py |

---

## 🚧 Future Extensions

Potential enhancements:
- Add more pre-trained models (YOLO, Mask R-CNN)
- Implement visual SLAM
- Add augmented reality overlays
- Real-time webcam processing
- Multi-object tracking
- Scene understanding with transformers

---

## 📖 References

- KITTI Vision Benchmark: http://www.cvlibs.net/datasets/kitti/
- OpenCV Documentation: https://docs.opencv.org/
- PyTorch Vision: https://pytorch.org/vision/
- Computer Vision: Algorithms and Applications (Szeliski)

---

## 👤 Author

**Graduate Student - RIT CSCI.631**
Foundations of Computer Vision Course Project

---

## 📄 License

Educational project for CSCI.631 course at Rochester Institute of Technology.

---

## 🤝 Contributing

This is a course project. For questions or suggestions, please contact through the course platform.

---

**Happy Computing Vision! 🎥📸🤖**
"""

with open('README.md', 'w') as f:
    f.write(readme_content)

print("✓ README.md created")
print("\n" + "="*70)
print("ALL PROJECT FILES CREATED SUCCESSFULLY!")
print("="*70)
