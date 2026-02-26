"""
Module 3: Geometric Transformations
Topics: Projective Geometry, Camera Calibration, Homography, Panoramas
"""

import cv2
import numpy as np

class GeometricTransforms:
    def __init__(self):
        self.camera_matrix = None
        self.dist_coeffs = None

    def estimate_homography(self, pts_src, pts_dst):
        """
        Estimate homography matrix from point correspondences
        pts_src, pts_dst: Nx2 arrays of corresponding points
        """
        H, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)
        return H, mask

    def apply_homography(self, image, H, output_shape):
        """Apply homography transformation to image"""
        return cv2.warpPerspective(image, H, output_shape)

    def create_panorama(self, images):
        """
        Stitch multiple images into a panorama
        images: list of images to stitch
        """
        if len(images) < 2:
            return images[0] if images else None

        stitcher = cv2.Stitcher_create()
        status, panorama = stitcher.stitch(images)

        if status == cv2.Stitcher_OK:
            return panorama
        else:
            print(f"Stitching failed with status: {status}")
            return None

    def calibrate_camera(self, object_points, image_points, image_size):
        """
        Calibrate camera using checkerboard pattern
        object_points: list of 3D points in world coordinates
        image_points: list of 2D points in image coordinates
        """
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            object_points, image_points, image_size, None, None
        )

        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs

        return camera_matrix, dist_coeffs, rvecs, tvecs

    def undistort_image(self, image):
        """Remove lens distortion from image"""
        if self.camera_matrix is None:
            raise ValueError("Camera not calibrated. Run calibrate_camera first.")

        h, w = image.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )

        undistorted = cv2.undistort(image, self.camera_matrix, self.dist_coeffs,
                                    None, new_camera_matrix)
        return undistorted

    def perspective_transform(self, image, src_points, dst_points):
        """
        Apply perspective transformation
        src_points, dst_points: 4x2 arrays of corner points
        """
        M = cv2.getPerspectiveTransform(src_points.astype(np.float32),
                                       dst_points.astype(np.float32))
        h, w = image.shape[:2]
        return cv2.warpPerspective(image, M, (w, h))

    def affine_transform(self, image, src_points, dst_points):
        """
        Apply affine transformation
        src_points, dst_points: 3x2 arrays
        """
        M = cv2.getAffineTransform(src_points.astype(np.float32),
                                  dst_points.astype(np.float32))
        h, w = image.shape[:2]
        return cv2.warpAffine(image, M, (w, h))

    def rotate_image(self, image, angle, center=None, scale=1.0):
        """Rotate image around center"""
        h, w = image.shape[:2]
        if center is None:
            center = (w // 2, h // 2)

        M = cv2.getRotationMatrix2D(center, angle, scale)
        return cv2.warpAffine(image, M, (w, h))

    def rotate(self, image, angle, center=None, scale=1.0):
        """Rotate image around center (Alias for rotate_image)"""
        return self.rotate_image(image, angle, center, scale)

    def translate(self, image, x, y):
        """Translate image by x and y pixels"""
        M = np.float32([[1, 0, x], [0, 1, y]])
        h, w = image.shape[:2]
        return cv2.warpAffine(image, M, (w, h))

if __name__ == "__main__":
    # Example usage
    geo = GeometricTransforms()
    print("GeometricTransforms module ready")
