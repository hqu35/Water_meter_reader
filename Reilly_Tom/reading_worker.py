"""Locate digit windows and read a rectified water-meter register."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Ryan_Qu/Phase_single_digit_BB'))
sys.path.insert(0, str(ROOT / 'Ryan_Qu/Phase_reading_from_single_BB/keyboard_digit_annotation'))
sys.path.insert(0, str(ROOT / 'Jiwoo_Hong/stage3/integration'))
from geometry_filter import CONFIDENCE_THRESHOLD, filter_digit_windows
from prepare import rectify
from infer import load_model, recognize
from water_meter_stage3_dataset import IMAGE_TRANSFORM


def pad_digit(image):
    """Fit an RGB digit crop inside a centered 32 by 64 black canvas."""
    height, width = image.shape[:2]
    scale = min(32 / width, 64 / height)
    new_width = max(1, min(32, round(width * scale)))
    new_height = max(1, min(64, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    canvas = np.zeros((64, 32, 3), dtype=np.uint8)
    x, y = (32 - new_width) // 2, (64 - new_height) // 2
    canvas[y:y + new_height, x:x + new_width] = resized
    return Image.fromarray(canvas)


class ReadingWorker:
    """Predict a five- or six-digit reading from an upright RGB register."""

    def __init__(self, localization_weights, recognition_weights, device):
        self.device = torch.device(f'cuda:{device}' if str(device).isdigit() else device)
        self.localizer = YOLO(str(localization_weights))
        self.recognizer = load_model(Path(recognition_weights)).to(self.device).eval()
        self.last_debug = {}

    def get_last_debug(self):
        """Return details of the most recent prediction for Task C."""
        return self.last_debug

    def predict(self, register_image):
        self.last_debug = {}
        if (not isinstance(register_image, np.ndarray)
                or register_image.dtype != np.uint8
                or register_image.ndim != 3 or register_image.shape[2] != 3
                or register_image.size == 0):
            self.last_debug['error'] = 'Expected a nonempty RGB uint8 image'
            return None
        try:
            bgr = np.ascontiguousarray(register_image[:, :, ::-1])
            result = self.localizer.predict(
                bgr, imgsz=640, conf=CONFIDENCE_THRESHOLD,
                device=str(self.device), verbose=False,
            )[0]
            if result.boxes is None or result.keypoints is None:
                self.last_debug['error'] = 'No digit detections'
                return None
            boxes = result.boxes.xyxy.cpu().numpy()
            points = result.keypoints.xy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            detections = [
                {'box': box.tolist(), 'quad': quad.tolist(), 'score': float(score)}
                for box, quad, score in zip(boxes, points, scores)
            ]
            keep, removed = filter_digit_windows(detections)
            keep.sort(key=lambda i: float(points[i, :, 0].mean()))
            self.last_debug = {
                'detections': detections, 'kept_indices': keep,
                'rejected': removed, 'digit_count': len(keep),
            }
            if len(keep) not in (5, 6):
                self.last_debug['error'] = f'Expected 5 or 6 digits; detected {len(keep)}'
                return None
            crops = []
            for i in keep:
                quad = points[i].astype(np.float32)
                if not np.isfinite(quad).all() or abs(cv2.contourArea(quad)) < 1:
                    self.last_debug['error'] = 'Invalid digit quadrilateral'
                    return None
                crops.append(pad_digit(rectify(register_image, quad)))
            if self.device.type == 'cpu':
                reading = recognize(self.recognizer, crops)['reading']
            else:
                images = torch.stack([IMAGE_TRANSFORM(crop) for crop in crops])
                with torch.inference_mode():
                    logits = self.recognizer(images.unsqueeze(0).to(self.device))
                reading = ''.join(str(d) for d in logits.argmax(dim=-1)[0].tolist())
            self.last_debug['reading'] = reading
            return reading
        except (ValueError, cv2.error) as error:
            self.last_debug['error'] = str(error)
            return None
