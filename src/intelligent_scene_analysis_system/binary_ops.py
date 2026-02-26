"""
Module 6: Binary Image Operations
Topics: Moments, Segmentation, Morphological Operations, Background Subtraction
"""

import cv2
import numpy as np

class BinaryOperations:
    def __init__(self):
        self.bg_subtractor = None

    def threshold_binary(self, image, threshold=127, max_value=255):
        """Apply binary thresholding"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, binary = cv2.threshold(gray, threshold, max_value, cv2.THRESH_BINARY)
        return binary

    def adaptive_threshold(self, image, max_value=255, block_size=11, C=2):
        """Apply adaptive thresholding"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        return cv2.adaptiveThreshold(gray, max_value, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, block_size, C)

    def otsu_threshold(self, image):
        """Apply Otsu's automatic thresholding"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def morphological_erosion(self, binary_image, kernel_size=5, iterations=1):
        """Apply morphological erosion"""
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.erode(binary_image, kernel, iterations=iterations)

    def morphological_dilation(self, binary_image, kernel_size=5, iterations=1):
        """Apply morphological dilation"""
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.dilate(binary_image, kernel, iterations=iterations)

    def morphological_opening(self, binary_image, kernel_size=5):
        """Apply morphological opening (erosion followed by dilation)"""
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

    def morphological_closing(self, binary_image, kernel_size=5):
        """Apply morphological closing (dilation followed by erosion)"""
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)

    def morphological_gradient(self, binary_image, kernel_size=5):
        """Apply morphological gradient"""
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.morphologyEx(binary_image, cv2.MORPH_GRADIENT, kernel)

    def find_contours(self, binary_image):
        """
        Find contours in binary image
        Returns: list of contours
        """
        contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_TREE,
                                              cv2.CHAIN_APPROX_SIMPLE)
        return contours, hierarchy

    def compute_moments(self, contour):
        """
        Compute image moments for a contour
        Returns: moments dictionary
        """
        moments = cv2.moments(contour)
        return moments

    def compute_centroid(self, moments):
        """Compute centroid from moments"""
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            return (cx, cy)
        return None

    def compute_hu_moments(self, moments):
        """Compute Hu moments (scale, rotation invariant)"""
        return cv2.HuMoments(moments)

    def watershed_segmentation(self, image):
        """Apply watershed segmentation"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Noise removal
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

        # Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)

        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)

        # Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)

        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        # Apply watershed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(image, markers)

        return markers

    def background_subtraction_mog2(self, frame, history=500, var_threshold=16):
        """
        Apply background subtraction using MOG2
        Use for video sequences
        """
        if self.bg_subtractor is None:
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=history, varThreshold=var_threshold, detectShadows=True
            )

        fg_mask = self.bg_subtractor.apply(frame)
        return fg_mask

    def connected_components(self, binary_image):
        """Find connected components"""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        return num_labels, labels, stats, centroids

if __name__ == "__main__":
    # Example usage
    binary_ops = BinaryOperations()
    print("BinaryOperations module ready")
