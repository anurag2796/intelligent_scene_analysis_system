"""
Module 5: Edge Detection and Line/Circle Finding
Topics: Edge Detection, Hough Transform, RANSAC
"""

import cv2
import numpy as np
from sklearn.linear_model import RANSACRegressor

class EdgeDetector:
    def __init__(self):
        pass

    def canny_edge(self, image, low_threshold=50, high_threshold=150):
        """Apply Canny edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        return cv2.Canny(gray, low_threshold, high_threshold)

    def sobel_edge(self, image, ksize=3):
        """Apply Sobel edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)

        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        magnitude = np.uint8(255 * magnitude / np.max(magnitude))

        return magnitude, sobel_x, sobel_y

    def sobel_edges(self, image, ksize=3):
        """Alias for sobel_edge"""
        magnitude, sobel_x, sobel_y = self.sobel_edge(image, ksize)
        return magnitude

    def prewitt_edges(self, image):
        """Apply Prewitt edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        kernel_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=int)
        kernel_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=int)

        prewitt_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
        prewitt_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)

        magnitude = np.sqrt(prewitt_x**2 + prewitt_y**2)
        magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        return magnitude

    def roberts_edges(self, image):
        """Apply Roberts cross edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        roberts_x = np.array([[1, 0], [0, -1]], dtype=int)
        roberts_y = np.array([[0, 1], [-1, 0]], dtype=int)

        rx = cv2.filter2D(gray, cv2.CV_64F, roberts_x)
        ry = cv2.filter2D(gray, cv2.CV_64F, roberts_y)

        magnitude = np.sqrt(rx**2 + ry**2)
        magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        return magnitude

    def laplacian_edge(self, image, ksize=3):
        """Apply Laplacian edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        laplacian = np.uint8(np.absolute(laplacian))

        return laplacian

    def hough_lines(self, edge_image, rho=1, theta=np.pi/180, threshold=100):
        """
        Detect lines using Hough Transform
        Returns: list of lines in (rho, theta) format
        """
        lines = cv2.HoughLines(edge_image, rho, theta, threshold)
        return lines

    def hough_lines_p(self, edge_image, rho=1, theta=np.pi/180, threshold=50,
                      min_line_length=50, max_line_gap=10):
        """
        Detect line segments using Probabilistic Hough Transform
        Returns: list of line segments [(x1, y1, x2, y2), ...]
        """
        lines = cv2.HoughLinesP(edge_image, rho, theta, threshold,
                               minLineLength=min_line_length,
                               maxLineGap=max_line_gap)
        return lines

    def hough_circles(self, image, dp=1, min_dist=50, param1=100, param2=30,
                     min_radius=10, max_radius=100):
        """
        Detect circles using Hough Circle Transform
        Returns: list of circles [(x, y, radius), ...]
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp, min_dist,
                                  param1=param1, param2=param2,
                                  minRadius=min_radius, maxRadius=max_radius)

        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            return circles.tolist()
        return []

    def ransac_line_fitting(self, points, residual_threshold=3.0):
        """
        Fit line to points using RANSAC
        points: Nx2 array of (x, y) coordinates
        Returns: line parameters (slope, intercept), inlier mask
        """
        if len(points) < 2:
            return None, None

        X = points[:, 0].reshape(-1, 1)
        y = points[:, 1]

        ransac = RANSACRegressor(residual_threshold=residual_threshold,
                                random_state=42)
        ransac.fit(X, y)

        inlier_mask = ransac.inlier_mask_
        slope = ransac.estimator_.coef_[0]
        intercept = ransac.estimator_.intercept_

        return (slope, intercept), inlier_mask

    def ransac_homography(self, src_pts, dst_pts, threshold=5.0):
        """
        Estimate homography using RANSAC
        Returns: homography matrix, inlier mask
        """
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, threshold)
        return H, mask

    def draw_lines(self, image, lines, color=(0, 255, 0), thickness=2):
        """Draw lines on image"""
        result = image.copy()

        if lines is None:
            return result

        for line in lines:
            if len(line.shape) > 1:
                rho, theta = line[0]
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                cv2.line(result, (x1, y1), (x2, y2), color, thickness)
            else:
                x1, y1, x2, y2 = line
                cv2.line(result, (x1, y1), (x2, y2), color, thickness)

        return result

    def draw_circles(self, image, circles, color=(0, 255, 0), thickness=2):
        """Draw circles on image"""
        result = image.copy()

        for circle in circles:
            x, y, r = circle
            cv2.circle(result, (x, y), r, color, thickness)
            cv2.circle(result, (x, y), 2, (0, 0, 255), 3)  # Center point

        return result

if __name__ == "__main__":
    # Example usage
    edge_det = EdgeDetector()
    print("EdgeDetector module ready")
