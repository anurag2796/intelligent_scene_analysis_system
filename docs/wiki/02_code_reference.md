# 02 — Code Reference

A comprehensive walk-through of every public class and function. Signatures use Python 3.10+ type notation.

---

## `ImagePreprocessor` — `preprocessing.py`

Handles all raw image I/O and colour-space transformations.

```python
class ImagePreprocessor:
    supported_formats: list[str]  # ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
```

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `load_image` | `(image_path: str \| Path) -> np.ndarray` | BGR uint8 array | Raises `ValueError` if OpenCV returns `None` |
| `bgr_to_rgb` | `(image: np.ndarray) -> np.ndarray` | RGB uint8 | Swaps channel order for Matplotlib / PyTorch |
| `rgb_to_grayscale` | `(image: np.ndarray) -> np.ndarray` | Grayscale uint8 | No-op if already 2-D |
| `rgb_to_hsv` | `(image: np.ndarray) -> np.ndarray` | HSV uint8 | Hue ∈ [0, 180] in OpenCV convention |
| `normalize_intensity` | `(image: np.ndarray) -> np.ndarray` | float32 in [0,1] | Pixel-wise divide-by-255 |
| `histogram_equalization` | `(image: np.ndarray) -> np.ndarray` | uint8 | YUV-space for colour; direct for grayscale |
| `adjust_gamma` | `(image, gamma=1.0) -> np.ndarray` | uint8 | LUT-based; gamma>1 brightens |
| `resize_image` | `(image, width=None, height=None, scale=None) -> np.ndarray` | uint8 | Preserves aspect ratio; INTER_LINEAR interp |

---

## `ImageFilter` — `filtering.py`

Linear and nonlinear spatial filters plus noise injection utilities.

```python
class ImageFilter: pass  # stateless
```

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `gaussian_blur` | `(image, kernel_size=(5,5), sigma=1.0)` | uint8 | Linear; good for Gaussian noise |
| `box_filter` | `(image, kernel_size=(5,5))` | uint8 | Uniform average filter |
| `median_filter` | `(image, kernel_size=5)` | uint8 | Nonlinear; best for salt-and-pepper |
| `bilateral_filter` | `(image, d=9, sigma_color=75, sigma_space=75)` | uint8 | Edge-preserving smoothing |
| `sharpen` | `(image)` | uint8 | 3×3 Laplacian sharpening kernel |
| `custom_convolution` | `(image, kernel: np.ndarray)` | uint8 | Delegates to `cv2.filter2D` |
| `add_gaussian_noise` | `(image, mean=0, sigma=25)` | uint8 | Clips to [0,255] |
| `add_salt_pepper_noise` | `(image, salt_prob=0.01, pepper_prob=0.01)` | uint8 | Independent Bernoulli per pixel |
| `unsharp_masking` | `(image, sigma=1.0, strength=1.5)` | uint8 | Classical unsharp mask via `addWeighted` |

---

## `GeometricTransforms` — `geometry.py`

Projective geometry, camera calibration, and spatial transformations.

```python
class GeometricTransforms:
    camera_matrix: np.ndarray | None
    dist_coeffs: np.ndarray | None
```

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `estimate_homography` | `(pts_src, pts_dst) -> (H, mask)` | 3×3 matrix, inlier mask | RANSAC threshold = 5.0 px |
| `apply_homography` | `(image, H, output_shape)` | warped image | `cv2.warpPerspective` |
| `create_panorama` | `(images: list)` | stitched image or `None` | Uses `cv2.Stitcher_create()` |
| `calibrate_camera` | `(object_points, image_points, image_size)` | `(K, D, rvecs, tvecs)` | Stores K, D on `self` |
| `undistort_image` | `(image)` | undistorted image | Requires prior `calibrate_camera` call |
| `perspective_transform` | `(image, src_points, dst_points)` | warped image | 4-point perspective warp |
| `affine_transform` | `(image, src_points, dst_points)` | warped image | 3-point affine warp |
| `rotate_image` / `rotate` | `(image, angle, center=None, scale=1.0)` | rotated image | Rotates around `center` (defaults to image centre) |
| `translate` | `(image, x, y)` | translated image | Pixel-shift via affine matrix |

---

## `ObjectDetector` — `detection.py`

Classical object detection with evaluation metrics.

```python
class ObjectDetector:
    detections: list  # scratch list; cleared between independent calls
```

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `template_matching` | `(image, template, method=TM_CCOEFF_NORMED, threshold=0.8)` | `(boxes, scores)` | Returns all locations above threshold |
| `non_max_suppression` / `apply_nms` | `(boxes, scores, threshold=0.3)` | filtered `boxes` | Pure NumPy; IoU-based greedy NMS |
| `compute_iou` / `calculate_iou` | `(box1, box2)` | `float` in [0,1] | Box format: `[x, y, w, h]` |
| `compute_precision_recall` / `evaluate_detection` | `(pred_boxes, gt_boxes, iou_threshold=0.5)` | `(precision, recall, f1)` | Greedy matching of pred→GT |
| `threshold_detection` | `(image, lower_bound, upper_bound)` | binary mask | `cv2.inRange` colour/intensity gate |

---

## `EdgeDetector` — `edges.py`

Edge operators plus Hough transform and RANSAC geometry fitting.

```python
class EdgeDetector: pass  # stateless
```

| Method | Returns | Algorithm |
|---|---|---|
| `canny_edge(image, low=50, high=150)` | binary edge map | Canny (hysteresis thresholding) |
| `sobel_edge(image, ksize=3)` | `(magnitude, Gx, Gy)` | Sobel XY gradient |
| `sobel_edges(image)` | magnitude only | Alias for above |
| `prewitt_edges(image)` | magnitude | Prewitt 3×3 kernels |
| `roberts_edges(image)` | magnitude | Roberts 2×2 cross |
| `laplacian_edge(image, ksize=3)` | Laplacian abs | Second derivative |
| `hough_lines(edge_image, ...)` | `lines` in (ρ, θ) | Standard Hough |
| `hough_lines_p(edge_image, ...)` | segments `[(x1,y1,x2,y2)]` | Probabilistic Hough |
| `hough_circles(image, ...)` | `[(x, y, r)]` | Gradient Hough circles |
| `ransac_line_fitting(points, residual_threshold=3.0)` | `((slope, intercept), mask)` | `sklearn.RANSACRegressor` |
| `ransac_homography(src_pts, dst_pts, threshold=5.0)` | `(H, mask)` | `cv2.findHomography(RANSAC)` |
| `draw_lines(image, lines)` | annotated image | Supports both Hough formats |
| `draw_circles(image, circles)` | annotated image | Draws outline + centre dot |

---

## `BinaryOperations` — `binary_ops.py`

Thresholding, morphology, segmentation primitives.

```python
class BinaryOperations:
    bg_subtractor: cv2.BackgroundSubtractor | None
```

| Method | Notes |
|---|---|
| `threshold_binary(image, threshold=127)` | Simple global threshold |
| `adaptive_threshold(image, block_size=11, C=2)` | Gaussian adaptive; handles uneven lighting |
| `otsu_threshold(image)` | Automatic threshold selection |
| `morphological_erosion / dilation / opening / closing / gradient` | Square kernel; configurable size |
| `find_contours(binary_image)` | Returns `(contours, hierarchy)` — RETR_TREE |
| `compute_moments(contour)` | Returns OpenCV moments dict |
| `compute_centroid(moments)` | `(cx, cy)` or `None` if zero-area |
| `compute_hu_moments(moments)` | 7 Hu invariant moments |
| `watershed_segmentation(image)` | Full watershed with distance transform |
| `background_subtraction_mog2(frame, history=500)` | Lazy-initialises MOG2 subtractor on first call |
| `connected_components(binary_image)` | `(num_labels, labels, stats, centroids)` |

---

## `FrequencyDomain` — `frequency.py`

2-D Fourier and cosine transforms + frequency-domain filters.

```python
class FrequencyDomain: pass  # stateless
```

| Method | Notes |
|---|---|
| `fft_2d(image)` | Returns centred complex FFT (`np.fft.fftshift`) |
| `ifft_2d(fft_image)` | Returns real-part uint8 reconstruction |
| `magnitude_spectrum(fft_image)` | 20·log(|F|+1) for display |
| `phase_spectrum(fft_image)` | Angle of complex FFT |
| `lowpass_filter(image, cutoff_frequency=30)` | Ideal circular LP mask |
| `highpass_filter(image, cutoff_frequency=30)` | Complement of LP mask |
| `bandpass_filter(image, low_cutoff=20, high_cutoff=60)` | Annular mask |
| `gaussian_filter_freq(image, d0=30)` | Gaussian HP/LP |
| `remove_periodic_noise(image, noise_frequencies)` | Notch filter at given (u,v) pairs |
| `dct_2d(image)` | SciPy 2-D DCT (ortho normalised) |
| `idct_2d(dct_image)` | Inverse 2-D DCT → uint8 |

---

## `FeatureDetector` — `features.py`

Keypoint detection, descriptor computation, and matching.

```python
class FeatureDetector:
    sift: cv2.SIFT
    orb:  cv2.ORB
```

| Method | Notes |
|---|---|
| `harris_corner_detection(image, block_size=2, k=0.04)` | Returns float response map |
| `shi_tomasi_corners(image, max_corners=100, quality=0.01)` | Returns Nx2 float array |
| `fast_corner_detection(image, threshold=10)` | Returns `list[cv2.KeyPoint]` |
| `sift_features(image)` | Initialised in `__init__`; returns `(keypoints, descriptors)` |
| `orb_features(image)` | Uses `cv2.ORB_create()` |
| `match_features_bf(desc1, desc2, norm=NORM_L2, cross_check=True)` | Sorted by distance |
| `match_features_flann(desc1, desc2)` | KD-tree, Lowe ratio test at 0.7 |
| `extract_matched_points(kp1, kp2, matches)` | Returns `(src_pts, dst_pts)` Nx2 float32 |
| `compute_fundamental_matrix(pts1, pts2)` | RANSAC, 3px threshold, 99% confidence |
| `compute_essential_matrix(pts1, pts2, camera_matrix)` | RANSAC essential matrix |
| `laplacian_of_gaussian(image, sigma=1.0)` | Blob detection via LoG |

---

## `Reconstruction3D` — `reconstruction_3d.py`

Stereo vision and 3-D structure from motion primitives.

```python
class Reconstruction3D:
    camera_matrix: np.ndarray | None
    R: np.ndarray | None   # recovered rotation
    t: np.ndarray | None   # recovered translation
```

| Method | Notes |
|---|---|
| `set_camera_matrix(K)` | Stores intrinsics for downstream use |
| `recover_pose(E, pts1, pts2, K)` | `cv2.recoverPose`; sets `self.R`, `self.t` |
| `triangulate_points(pts1, pts2, P1, P2)` | Returns Nx3 float array in world coords |
| `stereo_rectify(K1, D1, K2, D2, size, R, t)` | Returns full rectification pack `(R1,R2,P1,P2,Q,roi1,roi2)` |
| `compute_disparity_map(left, right, numDisp=80, blockSize=15)` | StereoBM; returns `(raw, normalised_viz)` |
| `compute_disparity_sgbm(left, right, ...)` | StereoSGBM, float32/16 output |
| `disparity_to_depth(disparity, focal_length, baseline)` | `depth = (f·B) / d`; guards against zero |
| `reproject_to_3d(disparity, Q)` | `cv2.reprojectImageTo3D` |
| `estimate_pose_pnp(obj_pts, img_pts, K, D)` | `cv2.solvePnP` + Rodrigues conversion |
| `compute_reprojection_error(...)` | Mean pixel error across all points |
| `create_point_cloud(points_3d, colors=None)` | Returns `{'points': ..., 'colors': ...}` dict |

---

## `MotionAnalyzer` — `motion.py`

Frame-to-frame optical flow and object tracking.

```python
class MotionAnalyzer:
    prev_gray: np.ndarray | None
    prev_points: np.ndarray | None
    tracks: list
```

| Method | Notes |
|---|---|
| `lucas_kanade_optical_flow(prev, curr, prev_pts, ...)` | `cv2.calcOpticalFlowPyrLK`; returns `(next_pts, status, error)` |
| `farneback_optical_flow(prev, curr, ...)` | Dense flow field `(H, W, 2)` |
| `visualize_optical_flow(flow, image=None, step=16)` | Grid of arrows on image |
| `flow_to_hsv(flow)` | Hue=direction, Value=magnitude colour wheel |
| `initialize_tracking_points(image, max_corners=100)` | Goodness-to-track corners; sets `self.prev_gray/points` |
| `track_features(curr_image)` | Stateful LK tracking; returns `(good_curr, good_prev)` |
| `compute_motion_magnitude(prev_pts, curr_pts)` | Per-point Euclidean displacement |
| `draw_tracks(image, prev_pts, curr_pts)` | Lines + red dots at current position |
| `cam_shift_tracking(image, roi, ...)` | CAMShift on HSV backprojection |
| `mean_shift_tracking(image, roi, ...)` | MeanShift on HSV backprojection |

---

## `DeepLearningCV` — `deep_learning.py`

PyTorch-based inference wrapper for pretrained models.

```python
class DeepLearningCV:
    device: torch.device   # 'mps' | 'cuda' | 'cpu' — auto-selected
    transform: transforms.Compose  # Resize(224,224) + normalise(ImageNet)
```

| Method | Notes |
|---|---|
| `load_pretrained_resnet(num_classes=1000)` | ResNet-50, `eval()` mode; replaces `fc` for fine-tuning |
| `load_pretrained_vgg()` | VGG-16 |
| `classify_image(model, image, top_k=5)` | Returns `[{'class_idx': int, 'probability': float}]` |
| `segment_image_deeplab(image)` | DeepLabV3-ResNet50; returns per-pixel class index array |
| `detect_objects_faster_rcnn(image, conf_threshold=0.5)` | Returns `(boxes[N,4], labels[N], scores[N])` |
| `extract_features_cnn(model, image, layer_name='avgpool')` | Forward hook approach; returns flattened feature vector |
| `fine_tune_model(base_model, train_loader, epochs=10, lr=0.001)` | CrossEntropyLoss + Adam; returns trained model |

```python
class SimpleCNN(nn.Module):
    """3-block conv network: Conv(3→32)→Pool → Conv(32→64)→Pool → Conv(64→128)→Pool → FC(→num_classes)"""
```

---

## Standalone utilities — `utils.py`

Module-level functions (no class needed).

| Function | Notes |
|---|---|
| `display_image(image, title, cmap)` | Matplotlib single-image display |
| `display_images_grid(images, titles, rows, cols)` | Grid layout |
| `save_image(image, path)` | Auto-converts RGB→BGR before `cv2.imwrite` |
| `create_side_by_side(img1, img2)` | Normalises to same height, hstacks |
| `draw_bounding_boxes(image, boxes)` | `[x,y,w,h]` format |
| `compute_fps(start, end, frame_count)` | Simple elapsed-time FPS calculator |
| `create_color_map(num_classes)` | Seeded random colours |
| `overlay_mask(image, mask, alpha, color)` | Weighted blend of coloured mask |
| `normalize_image(image)` | Stretches min→0, max→255 |
| `resize_maintain_aspect(image, target_size)` | Fits longest side to target |
| `download_sample_data()` | Prints KITTI / COCO / TUM dataset URLs |
