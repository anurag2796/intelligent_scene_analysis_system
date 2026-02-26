"""
Utility Functions
Helper functions for visualization and data handling
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def display_image(image, title="Image", cmap=None):
    """Display single image using matplotlib"""
    plt.figure(figsize=(10, 8))
    if cmap:
        plt.imshow(image, cmap=cmap)
    else:
        plt.imshow(image)
    plt.title(title)
    plt.axis('off')
    plt.show()

def display_images_grid(images, titles, rows=2, cols=3, figsize=(15, 10)):
    """Display multiple images in a grid"""
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.ravel()

    for idx, (img, title) in enumerate(zip(images, titles)):
        if idx < len(axes):
            if len(img.shape) == 2:
                axes[idx].imshow(img, cmap='gray')
            else:
                axes[idx].imshow(img)
            axes[idx].set_title(title)
            axes[idx].axis('off')

    plt.tight_layout()
    plt.show()

def save_image(image, path):
    """Save image to file"""
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, image)
    print(f"Image saved to {path}")

def create_side_by_side(img1, img2, labels=None):
    """Create side-by-side comparison of two images"""
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)

    # Resize to same height
    h = max(img1.shape[0], img2.shape[0])
    img1_resized = cv2.resize(img1, (int(img1.shape[1] * h / img1.shape[0]), h))
    img2_resized = cv2.resize(img2, (int(img2.shape[1] * h / img2.shape[0]), h))

    # Concatenate
    combined = np.hstack([img1_resized, img2_resized])

    return combined

def draw_bounding_boxes(image, boxes, color=(0, 255, 0), thickness=2):
    """Draw bounding boxes on image"""
    result = image.copy()

    for box in boxes:
        if len(box) == 4:
            x, y, w, h = box
            cv2.rectangle(result, (int(x), int(y)), (int(x+w), int(y+h)),
                         color, thickness)

    return result

def compute_fps(start_time, end_time, frame_count):
    """Compute frames per second"""
    elapsed = end_time - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    return fps

def create_color_map(num_classes):
    """Create color map for visualization"""
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    return colors

def overlay_mask(image, mask, alpha=0.5, color=(0, 255, 0)):
    """Overlay binary mask on image"""
    result = image.copy()

    if len(mask.shape) == 2:
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    else:
        mask_3ch = mask

    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color

    # Blend
    result = cv2.addWeighted(result, 1 - alpha, colored_mask, alpha, 0)

    return result

def normalize_image(image):
    """Normalize image to [0, 255]"""
    normalized = (image - image.min()) / (image.max() - image.min()) * 255
    return normalized.astype(np.uint8)

def resize_maintain_aspect(image, target_size):
    """Resize image while maintaining aspect ratio"""
    h, w = image.shape[:2]

    if w > h:
        new_w = target_size
        new_h = int(h * target_size / w)
    else:
        new_h = target_size
        new_w = int(w * target_size / h)

    resized = cv2.resize(image, (new_w, new_h))

    return resized

def download_sample_data():
    """
    Instructions for downloading sample datasets
    """
    print("\n" + "="*60)
    print("DATASET DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("\nRecommended Dataset: KITTI Vision Benchmark")
    print("-" * 60)
    print("1. Visit: http://www.cvlibs.net/datasets/kitti/")
    print("2. Navigate to 'Raw Data' section")
    print("3. Download: 'synced+rectified data' (any category)")
    print("4. Extract to: ./data/kitti/")
    print("\nAlternative Datasets:")
    print("-" * 60)
    print("• COCO: https://cocodataset.org/ (object detection)")
    print("• TUM RGB-D: https://vision.in.tum.de/data/datasets/rgbd-dataset")
    print("• Middlebury Stereo: https://vision.middlebury.edu/stereo/data/")
    print("\nQuick Test:")
    print("-" * 60)
    print("• Use any image from your computer")
    print("• Place in: ./data/sample_image.jpg")
    print("="*60 + "\n")

if __name__ == "__main__":
    print("Utility functions module")
    download_sample_data()
