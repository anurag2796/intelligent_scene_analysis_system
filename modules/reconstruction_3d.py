"""
Module 9: 3D Reconstruction
Topics: Camera Pose, Essential Matrix, Triangulation, Stereo Vision
"""

import cv2
import numpy as np

class Reconstruction3D:
    def __init__(self):
        self.camera_matrix = None
        self.R = None  # Rotation matrix
        self.t = None  # Translation vector

    def set_camera_matrix(self, camera_matrix):
        """Set camera intrinsic matrix"""
        self.camera_matrix = camera_matrix

    def recover_pose(self, essential_matrix, pts1, pts2, camera_matrix):
        """
        Recover camera pose from essential matrix
        Returns: rotation matrix, translation vector, inlier mask
        """
        _, R, t, mask = cv2.recoverPose(essential_matrix, pts1, pts2, camera_matrix)

        self.R = R
        self.t = t

        return R, t, mask

    def triangulate_points(self, pts1, pts2, camera_matrix, R, t):
        """
        Triangulate 3D points from two views
        pts1, pts2: corresponding 2D points in two images
        Returns: 4xN homogeneous 3D points
        """
        # Projection matrices
        P1 = camera_matrix @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = camera_matrix @ np.hstack([R, t])

        # Triangulate
        points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)

        # Convert to 3D
        points_3d = points_4d[:3] / points_4d[3]

        return points_3d.T

    def stereo_rectify(self, camera_matrix1, dist_coeffs1, camera_matrix2,
                       dist_coeffs2, image_size, R, t):
        """
        Compute rectification transforms for stereo pair
        Returns: rectification parameters
        """
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            camera_matrix1, dist_coeffs1,
            camera_matrix2, dist_coeffs2,
            image_size, R, t,
            alpha=0
        )

        return R1, R2, P1, P2, Q, roi1, roi2

    def compute_disparity_map(self, left_image, right_image, num_disparities=16*5,
                             block_size=15):
        """
        Compute disparity map from stereo pair
        Returns: disparity map
        """
        if len(left_image.shape) == 3:
            left_gray = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_image
            right_gray = right_image

        # Create stereo matcher
        stereo = cv2.StereoBM_create(numDisparities=num_disparities,
                                     blockSize=block_size)

        # Compute disparity
        disparity = stereo.compute(left_gray, right_gray)

        # Normalize for visualization
        disparity_normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
        disparity_normalized = np.uint8(disparity_normalized)

        return disparity, disparity_normalized

    def compute_disparity_sgbm(self, left_image, right_image, min_disparity=0,
                               num_disparities=16*5, block_size=11):
        """
        Compute disparity using Semi-Global Block Matching (more accurate)
        Returns: disparity map
        """
        if len(left_image.shape) == 3:
            left_gray = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_image
            right_gray = right_image

        # Create SGBM matcher
        stereo = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size**2,
            P2=32 * 3 * block_size**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )

        disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

        return disparity

    def disparity_to_depth(self, disparity, focal_length, baseline):
        """
        Convert disparity to depth map
        depth = (focal_length * baseline) / disparity
        """
        # Avoid division by zero
        disparity[disparity == 0] = 0.1

        depth = (focal_length * baseline) / disparity

        return depth

    def reproject_to_3d(self, disparity, Q):
        """
        Reproject disparity to 3D points using Q matrix
        Returns: 3D point cloud
        """
        points_3d = cv2.reprojectImageTo3D(disparity, Q)

        return points_3d

    def estimate_pose_pnp(self, object_points, image_points, camera_matrix, dist_coeffs):
        """
        Estimate camera pose using PnP (Perspective-n-Point)
        object_points: 3D points in world coordinates
        image_points: corresponding 2D points in image
        Returns: rotation vector, translation vector
        """
        success, rvec, tvec = cv2.solvePnP(object_points, image_points,
                                           camera_matrix, dist_coeffs)

        if success:
            # Convert rotation vector to matrix
            R, _ = cv2.Rodrigues(rvec)
            return R, tvec

        return None, None

    def compute_reprojection_error(self, object_points, image_points, rvec, tvec,
                                   camera_matrix, dist_coeffs):
        """
        Compute reprojection error for pose estimation
        """
        projected_points, _ = cv2.projectPoints(object_points, rvec, tvec,
                                               camera_matrix, dist_coeffs)

        projected_points = projected_points.reshape(-1, 2)
        error = np.sqrt(np.sum((image_points - projected_points)**2, axis=1))
        mean_error = np.mean(error)

        return mean_error, error

    def create_point_cloud(self, points_3d, colors=None):
        """
        Create colored point cloud (returns data structure)
        points_3d: Nx3 array of 3D points
        colors: Nx3 array of RGB colors (optional)
        """
        point_cloud = {
            'points': points_3d,
            'colors': colors if colors is not None else np.ones_like(points_3d) * 255
        }

        return point_cloud

if __name__ == "__main__":
    # Example usage
    recon_3d = Reconstruction3D()
    print("Reconstruction3D module ready")
