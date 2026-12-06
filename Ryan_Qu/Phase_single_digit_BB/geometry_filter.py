"""Conservative filtering of YOLO Pose digit-window proposals."""
import cv2
import numpy as np


def filter_detections(detections, profile):
    if len(detections) < 3:
        return list(range(len(detections))), {}
    boxes = np.asarray([d['box'] for d in detections], dtype=float)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    areas = widths * heights
    ratios = widths / np.maximum(heights, 1e-6)
    median_width = np.median(widths)
    median_height = np.median(heights)
    median_area = np.median(areas)
    median_ratio = np.median(ratios)
    median_y = np.median(centers[:, 1])
    minimum = profile['minimum']
    removed = {}
    for index, detection in enumerate(detections):
        quad = np.asarray(detection['quad'], dtype=np.float32)
        reasons = []
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
            reasons.append('invalid_quadrilateral')
        elif abs(cv2.contourArea(quad)) < 0.12 * max(areas[index], 1e-6):
            reasons.append('small_quadrilateral')
        if widths[index] < minimum * median_width:
            reasons.append('narrow')
        if heights[index] < minimum * median_height:
            reasons.append('short')
        if areas[index] < minimum * median_area:
            reasons.append('small_area')
        if ratios[index] < minimum * median_ratio:
            reasons.append('thin_aspect_ratio')
        if abs(centers[index, 1] - median_y) > profile['vertical'] * median_height:
            reasons.append('vertical_misalignment')
        if reasons:
            removed[index] = reasons
    # Only suppress near-identical detections, not adjacent touching wheels.
    ranked = sorted(range(len(detections)), key=lambda i: detections[i]['score'], reverse=True)
    kept = []
    for index in ranked:
        if index in removed:
            continue
        duplicate = False
        for prior in kept:
            left = np.maximum(boxes[index, :2], boxes[prior, :2])
            right = np.minimum(boxes[index, 2:], boxes[prior, 2:])
            intersection = np.maximum(right-left, 0).prod()
            union = areas[index] + areas[prior] - intersection
            if intersection / max(union, 1e-6) > 0.75:
                removed[index] = ['duplicate_overlap']
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
    return sorted(kept), removed


# Exploratory settings selected using the 111-image end-to-end evaluation set.
CONFIDENCE_THRESHOLD = 0.70
MINIMUM_WIDTH_RATIO = 0.65
PROFILE = {'minimum': 0.30, 'vertical': 0.85}


def filter_digit_windows(detections):
    """Return kept original indices and reasons for removed detections.

    Each detection has ``box`` (xyxy), ``quad`` (TL, BL, BR, TR),
    and ``score`` in register-image coordinates.
    """
    eligible = [i for i, d in enumerate(detections)
                if d['score'] >= CONFIDENCE_THRESHOLD]
    candidates = [detections[i] for i in eligible]
    keep, reasons = filter_detections(candidates, PROFILE)
    if len(candidates) >= 3:
        widths = np.array([d['box'][2] - d['box'][0] for d in candidates])
        median_width = np.median(widths)
        for i in keep[:]:
            if widths[i] < MINIMUM_WIDTH_RATIO * median_width:
                keep.remove(i)
                reasons[i] = ['narrow_below_65_percent_median']
    removed = {i: ['below_confidence_threshold'] for i in range(len(detections))
               if i not in eligible}
    removed.update({eligible[i]: reason for i, reason in reasons.items()})
    return [eligible[i] for i in keep], removed
