
"""
Module 10: Motion Analysis
Topics: Optical Flow, Object Tracking
"""

import cv2
import numpy as np

class MotionAnalyzer:
    def __init__(self):
        self.prev_gray = None
        self.prev_points = None
        self.tracks = []

    def lucas_kanade_optical_flow(self, prev_image, curr_image, prev_points,
                                   win_size=(15, 15), max_level=2):
        """
        Compute sparse optical flow using Lucas-Kanade method
        prev_points: Nx2 array of points to track
        Returns: new points, status, error
        """
        if len(prev_image.shape) == 3:
            prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_image

        if len(curr_image.shape) == 3:
            curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = curr_image

        # Reshape points for cv2
        prev_points = prev_points.reshape(-1, 1, 2).astype(np.float32)

        # Calculate optical flow
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_points, None,
            winSize=win_size, maxLevel=max_level
        )

        return next_points, status, error

    def farneback_optical_flow(self, prev_image, curr_image, pyr_scale=0.5,
                               levels=3, winsize=15, iterations=3, poly_n=5,
                               poly_sigma=1.2):
        """
        Compute dense optical flow using Farneback method
        Returns: flow field (h, w, 2)
        """
        if len(prev_image.shape) == 3:
            prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_image

        if len(curr_image.shape) == 3:
            curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = curr_image

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, 0
        )

        return flow

    def visualize_optical_flow(self, flow, image=None, step=16):
        """
        Visualize optical flow as arrows or color-coded image
        Returns: visualization image
        """
        h, w = flow.shape[:2]

        if image is None:
            vis = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            vis = image.copy()

        # Draw arrows at regular grid
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                cv2.arrowedLine(vis, (x, y), (int(x + fx), int(y + fy)),
                              (0, 255, 0), 1, tipLength=0.3)

        return vis

    def flow_to_hsv(self, flow):
        """
        Convert optical flow to HSV color representation
        Hue = direction, Value = magnitude
        """
        h, w = flow.shape[:2]
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 1] = 255

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        return rgb

    def initialize_tracking_points(self, image, max_corners=100):
        """
        Initialize points to track using corner detection
        Returns: points array
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        points = cv2.goodFeaturesToTrack(gray, max_corners, 0.01, 10)

        self.prev_gray = gray
        self.prev_points = points

        return points

    def track_features(self, curr_image):
        """
        Track features from previous frame
        Returns: current points, previous points (matched)
        """
        if self.prev_gray is None or self.prev_points is None:
            raise ValueError("Initialize tracking first")

        if len(curr_image.shape) == 3:
            curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = curr_image

        # Calculate optical flow
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, self.prev_points, None
        )

        # Select good points
        good_curr = curr_points[status == 1]
        good_prev = self.prev_points[status == 1]

        # Update
        self.prev_gray = curr_gray
        self.prev_points = good_curr.reshape(-1, 1, 2)

        return good_curr, good_prev

    def compute_motion_magnitude(self, prev_points, curr_points):
        """
        Compute magnitude of motion between frames
        Returns: array of motion magnitudes
        """
        motion = curr_points - prev_points
        magnitude = np.sqrt(motion[:, 0]**2 + motion[:, 1]**2)

        return magnitude

    def draw_tracks(self, image, prev_points, curr_points, color=(0, 255, 0)):
        """Draw motion tracks on image"""
        vis = image.copy()

        for i, (prev, curr) in enumerate(zip(prev_points, curr_points)):
            a, b = prev.ravel()
            c, d = curr.ravel()

            # Draw line
            cv2.line(vis, (int(a), int(b)), (int(c), int(d)), color, 2)
            # Draw current point
            cv2.circle(vis, (int(c), int(d)), 3, (0, 0, 255), -1)

        return vis

    def cam_shift_tracking(self, image, roi, term_criteria=None):
        """
        Track object using CAMShift algorithm
        roi: (x, y, w, h) initial bounding box
        Returns: rotated bounding box, new roi
        """
        if term_criteria is None:
            term_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Calculate histogram of ROI
        x, y, w, h = roi
        roi_hsv = hsv[y:y+h, x:x+w]
        roi_hist = cv2.calcHist([roi_hsv], [0], None, [180], [0, 180])
        cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

        # Backproject
        dst = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)

        # Apply CAMShift
        ret, track_window = cv2.CamShift(dst, roi, term_criteria)

        return ret, track_window

    def mean_shift_tracking(self, image, roi, term_criteria=None):
        """
        Track object using MeanShift algorithm
        Returns: new roi
        """
        if term_criteria is None:
            term_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Calculate histogram of ROI
        x, y, w, h = roi
        roi_hsv = hsv[y:y+h, x:x+w]
        roi_hist = cv2.calcHist([roi_hsv], [0], None, [180], [0, 180])
        cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

        # Backproject
        dst = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)

        # Apply MeanShift
        ret, track_window = cv2.meanShift(dst, roi, term_criteria)

        return track_window

if __name__ == "__main__":
    # Example usage
    motion = MotionAnalyzer()
    print("MotionAnalyzer module ready")
