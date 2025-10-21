"""
Module 8: Feature Detection and Matching
Topics: Laplacians, Corners, Feature Matching, Correspondence Problem
"""

import cv2
import numpy as np

class FeatureDetector:
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.orb = cv2.ORB_create()

    def harris_corner_detection(self, image, block_size=2, ksize=3, k=0.04):
        """
        Detect corners using Harris Corner Detector
        Returns: corner response image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        gray = np.float32(gray)
        dst = cv2.cornerHarris(gray, block_size, ksize, k)

        return dst

    def shi_tomasi_corners(self, image, max_corners=100, quality=0.01, min_distance=10):
        """
        Detect corners using Shi-Tomasi (Good Features to Track)
        Returns: list of corner coordinates
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        corners = cv2.goodFeaturesToTrack(gray, max_corners, quality, min_distance)

        if corners is not None:
            return corners.reshape(-1, 2)
        return []

    def fast_corner_detection(self, image, threshold=10):
        """
        Detect corners using FAST (Features from Accelerated Segment Test)
        Returns: list of keypoints
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        fast = cv2.FastFeatureDetector_create(threshold=threshold)
        keypoints = fast.detect(gray, None)

        return keypoints

    def sift_features(self, image):
        """
        Detect and compute SIFT features
        Returns: keypoints, descriptors
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        keypoints, descriptors = self.sift.detectAndCompute(gray, None)

        return keypoints, descriptors

    def orb_features(self, image):
        """
        Detect and compute ORB features
        Returns: keypoints, descriptors
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        return keypoints, descriptors

    def match_features_bf(self, desc1, desc2, norm_type=cv2.NORM_L2, cross_check=True):
        """
        Match features using Brute Force matcher
        Returns: list of matches
        """
        bf = cv2.BFMatcher(norm_type, crossCheck=cross_check)
        matches = bf.match(desc1, desc2)

        # Sort by distance
        matches = sorted(matches, key=lambda x: x.distance)

        return matches

    def match_features_flann(self, desc1, desc2):
        """
        Match features using FLANN matcher
        Returns: list of good matches
        """
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)

        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(desc1, desc2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        return good_matches

    def extract_matched_points(self, keypoints1, keypoints2, matches):
        """
        Extract coordinates of matched keypoints
        Returns: src_pts, dst_pts (Nx2 arrays)
        """
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches])
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches])

        return src_pts, dst_pts

    def draw_keypoints(self, image, keypoints, color=(0, 255, 0)):
        """Draw keypoints on image"""
        result = cv2.drawKeypoints(image, keypoints, None, color=color,
                                   flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        return result

    def draw_matches(self, img1, kp1, img2, kp2, matches, max_display=50):
        """Draw feature matches between two images"""
        result = cv2.drawMatches(img1, kp1, img2, kp2, matches[:max_display],
                                None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return result

    def compute_fundamental_matrix(self, pts1, pts2):
        """
        Compute fundamental matrix from point correspondences
        Returns: fundamental matrix, inlier mask
        """
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.99)
        return F, mask

    def compute_essential_matrix(self, pts1, pts2, camera_matrix):
        """
        Compute essential matrix from point correspondences
        Returns: essential matrix, inlier mask
        """
        E, mask = cv2.findEssentialMat(pts1, pts2, camera_matrix, cv2.RANSAC, 0.999, 1.0)
        return E, mask

    def laplacian_of_gaussian(self, image, sigma=1.0):
        """
        Apply Laplacian of Gaussian for blob detection
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)

        # Apply Laplacian
        log = cv2.Laplacian(blurred, cv2.CV_64F)

        return np.uint8(np.absolute(log))

if __name__ == "__main__":
    # Example usage
    feat_det = FeatureDetector()
    print("FeatureDetector module ready")
