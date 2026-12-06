"""Task A: detect the register, then return it as an upright RGB crop.

Place this file in your own directory at the top level of the repository.
"""

import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

RYAN_QU = Path(__file__).resolve().parents[1] / "Ryan_Qu"
sys.path.append(str(RYAN_QU / "Phase_detection"))
sys.path.append(str(RYAN_QU / "Phase_orientation_classifier"))

from orientation_classifier_reproduce.inference import OrientationPredictor
from register_detection_reproduce.inference import detections_from_result
from register_rectification.rectify_and_crop import aligned_crop
from stage1_support import config
from stage1_support.full_image_rectification import rectify_full_image


class RegisterWorker:
    def __init__(self, detection_weights, orientation_weights, device):
        self.device = device
        self.detector = YOLO(str(detection_weights), task="obb")
        self.classifier = OrientationPredictor(orientation_weights, device)

    def predict(self, image):
        """Take an RGB uint8 (H, W, 3) array; return an upright crop or None."""
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            return None

        # Ultralytics reads NumPy input as BGR. Every other step uses RGB.
        bgr_image = np.ascontiguousarray(image[:, :, ::-1])
        result = self.detector.predict(
            bgr_image,
            device=self.device,
            imgsz=config.CONFIG["imgsz"],
            conf=0.25,
            iou=0.7,
            verbose=False,
        )[0]
        try:
            detections = detections_from_result(result)
            if not detections:
                return None
            best = max(detections, key=lambda detection: detection["confidence"])

            # Corners are in original-image pixels, and both branches start there.
            # Both order them with ordered_corners(), so the long axis agrees.
            corners = best["corners_xy"]
            crop, _ = aligned_crop(image, corners, config.CONFIG["crop_margin_fraction"])
            full_image, _, _, _ = rectify_full_image(image, corners)

            angle, _ = self.classifier.predict_orientation(Image.fromarray(full_image))
            if angle == 180:
                crop = np.rot90(crop, 2)
            return np.ascontiguousarray(crop)
        except (ValueError, cv2.error):
            # Degenerate predicted corners make the geometry functions fail.
            logging.exception("Register rectification failed")
            return None