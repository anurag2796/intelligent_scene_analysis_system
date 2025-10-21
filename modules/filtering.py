"""
Module 2: Image Filtering
Topics: Basic Linear and Nonlinear Filtering
"""

import cv2
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter

class ImageFilter:
    def __init__(self):
        pass

    def gaussian_blur(self, image, kernel_size=(5, 5), sigma=1.0):
        """Apply Gaussian blur (linear filter)"""
        return cv2.GaussianBlur(image, kernel_size, sigma)

    def box_filter(self, image, kernel_size=(5, 5)):
        """Apply box/average filter (linear)"""
        return cv2.blur(image, kernel_size)

    def median_filter(self, image, kernel_size=5):
        """Apply median filter (nonlinear) - good for salt-and-pepper noise"""
        return cv2.medianBlur(image, kernel_size)

    def bilateral_filter(self, image, d=9, sigma_color=75, sigma_space=75):
        """Apply bilateral filter (nonlinear) - edge-preserving smoothing"""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

    def sharpen(self, image):
        """Apply sharpening kernel"""
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    def custom_convolution(self, image, kernel):
        """Apply custom convolution kernel"""
        return cv2.filter2D(image, -1, kernel)

    def add_gaussian_noise(self, image, mean=0, sigma=25):
        """Add Gaussian noise to image for testing filters"""
        noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def add_salt_pepper_noise(self, image, salt_prob=0.01, pepper_prob=0.01):
        """Add salt and pepper noise"""
        noisy = image.copy()
        # Salt
        salt = np.random.random(image.shape[:2]) < salt_prob
        noisy[salt] = 255
        # Pepper
        pepper = np.random.random(image.shape[:2]) < pepper_prob
        noisy[pepper] = 0
        return noisy

    def unsharp_masking(self, image, sigma=1.0, strength=1.5):
        """Apply unsharp masking for edge enhancement"""
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
        return sharpened

if __name__ == "__main__":
    # Example usage
    filter_obj = ImageFilter()
    print("ImageFilter module ready")
