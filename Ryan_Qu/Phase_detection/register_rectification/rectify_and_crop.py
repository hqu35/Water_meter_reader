"""Rectify and crop a register from an image and its oriented corners."""

import cv2
import numpy as np

from stage1_support.geometry import ordered_corners


def aligned_crop(image, corners, margin_fraction=0.03):
    """Warp a rectangle's long axis horizontally without reflection or transpose.

    Coordinates use pixel edges; OpenCV samples pixel centers. The half-pixel
    translations below reconcile those conventions. Border pixels are replicated
    if the predicted rectangle/margin goes outside the source image.
    """
    if not 0 <= margin_fraction <= 0.5:
        raise ValueError("Margin fraction must be between 0 and 0.5")
    q = ordered_corners(corners)
    center = q.mean(axis=0)
    expanded = center + (q - center) * (1 + 2 * margin_fraction)
    width = max(1, int(np.ceil(np.linalg.norm(expanded[1] - expanded[0]))))
    height = max(1, int(np.ceil(np.linalg.norm(expanded[2] - expanded[1]))))
    destination = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], np.float32
    )
    edge_transform = cv2.getPerspectiveTransform(
        expanded.astype(np.float32), destination
    )
    to_edges = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    to_centers = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
    transform = to_centers @ edge_transform @ to_edges
    crop = cv2.warpPerspective(
        np.asarray(image),
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    h, w = np.asarray(image).shape[:2]
    report = {
        "corners_xy": q.tolist(),
        "sampling_corners_xy": expanded.tolist(),
        "source_edge_to_crop_edge": edge_transform.tolist(),
        "width": width,
        "height": height,
        "margin_fraction": margin_fraction,
        "orientation_ambiguous_180": True,
        "near_square": bool(
            np.linalg.norm(q[1] - q[0]) / np.linalg.norm(q[2] - q[1]) < 1.1
        ),
        "border_replicated": bool((expanded < 0).any() or (expanded > [w, h]).any()),
    }
    return crop, report

