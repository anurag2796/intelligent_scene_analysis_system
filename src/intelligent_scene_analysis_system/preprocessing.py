"""
Module 1: Image Preprocessing
Topics: Light, Color, and Image Data
"""

import cv2
import numpy as np
from pathlib import Path

class ImagePreprocessor:
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

    def load_image(self, image_path):
        """Load image from file"""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return img

    def bgr_to_rgb(self, image):
        """Convert BGR (OpenCV default) to RGB"""
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def rgb_to_grayscale(self, image):
        """Convert RGB to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    def rgb_to_hsv(self, image):
        """Convert RGB to HSV color space"""
        return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    def normalize_intensity(self, image):
        """Normalize image intensity to [0, 1]"""
        return image.astype(np.float32) / 255.0

    def histogram_equalization(self, image):
        """Apply histogram equalization for contrast enhancement"""
        if len(image.shape) == 3:
            # Apply to each channel
            img_yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
            return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        else:
            return cv2.equalizeHist(image)

    def adjust_gamma(self, image, gamma=1.0):
        """Apply gamma correction"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 
                         for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def resize_image(self, image, width=None, height=None, scale=None):
        """Resize image while maintaining aspect ratio"""
        if scale:
            width = int(image.shape[1] * scale)
            height = int(image.shape[0] * scale)
        elif width and not height:
            aspect = width / image.shape[1]
            height = int(image.shape[0] * aspect)
        elif height and not width:
            aspect = height / image.shape[0]
            width = int(image.shape[1] * aspect)

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

if __name__ == "__main__":
    # Example usage
    preprocessor = ImagePreprocessor()
    print("ImagePreprocessor module ready")
