"""
Module 4: Object Detection
Topics: Template Matching, Thresholding, Non-Maximal Suppression, Precision/Recall, IOU
"""

import cv2
import numpy as np

class ObjectDetector:
    def __init__(self):
        self.detections = []

    def template_matching(self, image, template, method=cv2.TM_CCOEFF_NORMED, threshold=0.8):
        """
        Detect objects using template matching
        Returns: list of bounding boxes [(x, y, w, h), ...]
        """
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image

        if len(template.shape) == 3:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            template_gray = template

        result = cv2.matchTemplate(image_gray, template_gray, method)

        # Find locations above threshold
        locations = np.where(result >= threshold)

        h, w = template_gray.shape
        boxes = []
        scores = []

        for pt in zip(*locations[::-1]):
            boxes.append([pt[0], pt[1], w, h])
            scores.append(result[pt[1], pt[0]])

        return boxes, scores

    def non_max_suppression(self, boxes, scores, threshold=0.3):
        """
        Apply Non-Maximal Suppression to remove overlapping boxes
        boxes: list of [x, y, w, h]
        scores: confidence scores
        threshold: IOU threshold
        """
        if len(boxes) == 0:
            return []

        boxes = np.array(boxes)
        scores = np.array(scores)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h

            iou = intersection / (areas[i] + areas[order[1:]] - intersection)

            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]

        return boxes[keep].tolist()

    def apply_nms(self, boxes, scores, threshold=0.3):
        """Alias for non_max_suppression"""
        return self.non_max_suppression(boxes, scores, threshold)

    def calculate_iou(self, box1, box2):
        """Alias for compute_iou"""
        return self.compute_iou(box1, box2)

    def evaluate_detection(self, pred_boxes, gt_boxes, iou_threshold=0.5):
        """Alias for compute_precision_recall"""
        return self.compute_precision_recall(pred_boxes, gt_boxes, iou_threshold)

    def compute_iou(self, box1, box2):
        """
        Compute Intersection over Union between two boxes
        box format: [x, y, w, h]
        """
        x1_tl, y1_tl, w1, h1 = box1
        x2_tl, y2_tl, w2, h2 = box2

        x1_br, y1_br = x1_tl + w1, y1_tl + h1
        x2_br, y2_br = x2_tl + w2, y2_tl + h2

        # Intersection
        xi_tl = max(x1_tl, x2_tl)
        yi_tl = max(y1_tl, y2_tl)
        xi_br = min(x1_br, x2_br)
        yi_br = min(y1_br, y2_br)

        if xi_br <= xi_tl or yi_br <= yi_tl:
            return 0.0

        intersection = (xi_br - xi_tl) * (yi_br - yi_tl)
        union = w1 * h1 + w2 * h2 - intersection

        return intersection / union if union > 0 else 0.0

    def compute_precision_recall(self, pred_boxes, gt_boxes, iou_threshold=0.5):
        """
        Compute precision and recall metrics
        pred_boxes: predicted bounding boxes
        gt_boxes: ground truth bounding boxes
        """
        if len(pred_boxes) == 0:
            return 0.0, 0.0, 0.0

        if len(gt_boxes) == 0:
            return 0.0, 0.0, 0.0

        true_positives = 0
        matched_gt = set()

        for pred_box in pred_boxes:
            best_iou = 0
            best_gt_idx = -1

            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue

                iou = self.compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold:
                true_positives += 1
                matched_gt.add(best_gt_idx)

        precision = true_positives / len(pred_boxes) if len(pred_boxes) > 0 else 0
        recall = true_positives / len(gt_boxes) if len(gt_boxes) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return precision, recall, f1_score

    def threshold_detection(self, image, lower_bound, upper_bound):
        """
        Detect regions using color/intensity thresholding
        Returns: binary mask
        """
        return cv2.inRange(image, lower_bound, upper_bound)

if __name__ == "__main__":
    # Example usage
    detector = ObjectDetector()
    print("ObjectDetector module ready")
