"""
Main Pipeline Script
Demonstrates integration of all computer vision modules
"""
import ssl
import certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
import matplotlib.pyplot as plt


import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from intelligent_scene_analysis_system.preprocessing import ImagePreprocessor
from intelligent_scene_analysis_system.filtering import ImageFilter
from intelligent_scene_analysis_system.geometry import GeometricTransforms
from intelligent_scene_analysis_system.detection import ObjectDetector
from intelligent_scene_analysis_system.edges import EdgeDetector
from intelligent_scene_analysis_system.binary_ops import BinaryOperations
from intelligent_scene_analysis_system.frequency import FrequencyDomain
from intelligent_scene_analysis_system.features import FeatureDetector
from intelligent_scene_analysis_system.reconstruction_3d import Reconstruction3D
from intelligent_scene_analysis_system.motion import MotionAnalyzer
from intelligent_scene_analysis_system.deep_learning import DeepLearningCV

class ComputerVisionPipeline:
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.filter = ImageFilter()
        self.geometry = GeometricTransforms()
        self.detector = ObjectDetector()
        self.edge_detector = EdgeDetector()
        self.binary_ops = BinaryOperations()
        self.frequency = FrequencyDomain()
        self.features = FeatureDetector()
        self.reconstruction = Reconstruction3D()
        self.motion = MotionAnalyzer()
        self.dl_cv = DeepLearningCV()

        print("Computer Vision Pipeline initialized!")

    def run_full_pipeline(self, image_path):
        """
        Run complete pipeline demonstrating all topics
        """
        print(f"\n{'='*60}")
        print("COMPUTER VISION PIPELINE - FULL DEMONSTRATION")
        print(f"{'='*60}\n")

        # ============ TOPIC 1: Image Loading and Preprocessing ============
        print("Topic 1: Image Loading & Preprocessing")
        image = self.preprocessor.load_image(image_path)
        image_rgb = self.preprocessor.bgr_to_rgb(image)
        gray = self.preprocessor.rgb_to_grayscale(image_rgb)
        print(f"✓ Image loaded: {image.shape}")

        # ============ TOPIC 3: Filtering ============
        print("\nTopic 3: Linear and Nonlinear Filtering")
        gaussian = self.filter.gaussian_blur(image, kernel_size=(5, 5))
        bilateral = self.filter.bilateral_filter(image)
        print("✓ Applied Gaussian and bilateral filters")

        # ============ TOPIC 5: Edge Detection ============
        print("\nTopic 5: Edge Detection")
        edges = self.edge_detector.canny_edge(gray)
        lines = self.edge_detector.hough_lines_p(edges)
        circles = self.edge_detector.hough_circles(gray)
        print(f"✓ Detected {len(lines) if lines is not None else 0} lines")
        print(f"✓ Detected {len(circles)} circles")

        # ============ TOPIC 6: Binary Operations ============
        print("\nTopic 6: Binary Image Operations")
        binary = self.binary_ops.otsu_threshold(gray)
        opened = self.binary_ops.morphological_opening(binary)
        contours, _ = self.binary_ops.find_contours(opened)
        print(f"✓ Found {len(contours)} contours")

        if len(contours) > 0:
            moments = self.binary_ops.compute_moments(contours[0])
            centroid = self.binary_ops.compute_centroid(moments)
            print(f"✓ Largest contour centroid: {centroid}")

        # ============ TOPIC 7: Frequency Domain ============
        print("\nTopic 7: Fourier Transform")
        fft = self.frequency.fft_2d(gray)
        magnitude = self.frequency.magnitude_spectrum(fft)
        lowpass = self.frequency.lowpass_filter(gray, cutoff_frequency=30)
        print("✓ FFT computed and lowpass filter applied")

        # ============ TOPIC 8: Feature Detection ============
        print("\nTopic 8: Feature Detection")
        keypoints_sift, descriptors_sift = self.features.sift_features(gray)
        corners = self.features.shi_tomasi_corners(gray, max_corners=50)
        print(f"✓ Detected {len(keypoints_sift)} SIFT features")
        print(f"✓ Detected {len(corners)} corners")

        # ============ TOPIC 4: Object Detection ============
        print("\nTopic 4: Object Detection")
        # Simple thresholding-based detection
        mask = self.detector.threshold_detection(image,
                                                 np.array([0, 0, 100]),
                                                 np.array([100, 100, 255]))
        print("✓ Applied threshold-based detection")

        # ============ TOPIC 11: Deep Learning ============
        print("\nTopic 11: Deep Learning Classification")
        model = self.dl_cv.load_pretrained_resnet()
        predictions = self.dl_cv.classify_image(model, image_rgb, top_k=3)
        print("✓ Top-3 predictions from ResNet:")
        for i, pred in enumerate(predictions):
            print(f"  {i+1}. Class {pred['class_idx']}: {pred['probability']:.3f}")

        print(f"\n{'='*60}")
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}\n")

        return {
            'original': image_rgb,
            'gray': gray,
            'filtered': gaussian,
            'edges': edges,
            'binary': binary,
            'magnitude_spectrum': magnitude
        }

    def run_stereo_pipeline(self, left_image_path, right_image_path):
        """
        Run 3D reconstruction pipeline (Topic 9)
        """
        print(f"\n{'='*60}")
        print("3D RECONSTRUCTION PIPELINE")
        print(f"{'='*60}\n")

        # Load stereo pair
        left_img = self.preprocessor.load_image(left_image_path)
        right_img = self.preprocessor.load_image(right_image_path)

        # Compute disparity
        print("Computing disparity map...")
        disparity, disparity_viz = self.reconstruction.compute_disparity_map(
            left_img, right_img
        )
        print("✓ Disparity map computed")

        # Feature matching between views
        print("\nMatching features between views...")
        kp1, desc1 = self.features.sift_features(left_img)
        kp2, desc2 = self.features.sift_features(right_img)
        matches = self.features.match_features_bf(desc1, desc2)
        print(f"✓ Found {len(matches)} matches")

        # Extract matched points
        pts1, pts2 = self.features.extract_matched_points(kp1, kp2, matches[:50])

        # Estimate fundamental matrix
        F, mask = self.features.compute_fundamental_matrix(pts1, pts2)
        print("✓ Fundamental matrix estimated")

        return {
            'disparity': disparity_viz,
            'matches': matches,
            'fundamental_matrix': F
        }

    def run_motion_tracking_pipeline(self, video_path):
        """
        Run motion analysis pipeline (Topic 10)
        """
        print(f"\n{'=' * 60}")
        print("MOTION TRACKING PIPELINE")
        print(f"{'=' * 60}\n")

        cap = cv2.VideoCapture(video_path)

        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            print("Error: Could not read video")
            return

        # Initialize tracking
        print("Initializing feature tracking...")
        points = self.motion.initialize_tracking_points(prev_frame)
        print(f"✓ Tracking {len(points)} points")

        frame_count = 0
        while True:  # <- Process the whole video
            ret, curr_frame = cap.read()
            if not ret:
                break

            # Track features
            curr_points, prev_points = self.motion.track_features(curr_frame)

            # Compute optical flow
            flow = self.motion.farneback_optical_flow(prev_frame, curr_frame)

            # Visualize tracks
            tracked_img = self.motion.draw_tracks(curr_frame, prev_points, curr_points)

            cv2.imshow('Motion Tracking', tracked_img)
            # Wait 30ms per frame, or until user presses 'q'
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

            frame_count += 1
            prev_frame = curr_frame

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✓ Processed {frame_count} frames")
        print("Motion tracking completed!")


def main():
    """
    Main execution function
    """
    print("\n" + "="*60)
    print("COMPUTER VISION PROJECT - CSCI.631")
    print("Comprehensive Implementation of All Course Topics")
    print("="*60 + "\n")

    # Initialize pipeline
    pipeline = ComputerVisionPipeline()

    # OPTION 1: Run on a single image (your uploaded image, named image.jpg in data/)
    # image_path = "data/0000000000.png"
    #
    # if Path(image_path).exists():
    #     results = pipeline.run_full_pipeline(image_path)
    #     print("\n✓ Single image pipeline completed")
    #
    #     # Visualization of results
    #     plt.imshow(results['edges'], cmap='gray')
    #     plt.title('Detected Edges')
    #     plt.axis('off')
    #     plt.show()
    # else:
    #     print(f"Note: Place image at {image_path} to run the single image demo")

    # OPTION 2: Run stereo reconstruction on KITTI sample
    # Use actual images from KITTI dataset based on your folder structure
    # left_path = "data/2011_09_26_drive_0005_sync/image_02/data/0000000000.png"
    # right_path = "data/2011_09_26_drive_0005_sync/image_03/data/0000000000.png"
    #
    # if Path(left_path).exists() and Path(right_path).exists():
    #     stereo_results = pipeline.run_stereo_pipeline(left_path, right_path)
    #     #Visualization of disparity map
    #     plt.imshow(stereo_results['disparity'], cmap='plasma')
    #     plt.title('Disparity Map')
    #     plt.axis('off')
    #     plt.show()
    #     print("\n✓ Stereo (3D reconstruction) pipeline completed")
    # else:
    #     print(f"Note: Place left and right KITTI images at {left_path} and {right_path} to run the stereo pipeline")

    # OPTION 3: Run motion tracking on video (uncomment and set path if you want)
    video_path = "data/car-detection.mp4"
    # video_path = "data/store-aisle-detection.mp4"
    if Path(video_path).exists():
        pipeline.run_motion_tracking_pipeline(video_path)
        print("\n✓ Motion tracking pipeline completed")
    else:
        print(f"Note: Place video at {video_path} to run the motion tracking demo")

    print("\n" + "="*60)
    print("PROJECT DEMONSTRATION COMPLETE")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()

