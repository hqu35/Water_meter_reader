"""Rotate a full meter image while preserving its register coordinates."""

import math

import cv2
import numpy as np

from stage1_support.geometry import ordered_corners


def transform_points(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ np.asarray(matrix, dtype=np.float64)[:, :2].T + matrix[:, 2]


def rectify_full_image(image, corners):
    """Rotate the whole image on an expanded canvas and carry OBB points forward.

    Pixel coordinates refer to pixel centers; image bounds extend half a pixel
    beyond the centers. Positive OpenCV angles map the long axis to the right.
    """
    q = ordered_corners(corners)
    u = q[1] - q[0]
    angle = math.degrees(math.atan2(u[1], u[0]))
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(tuple(q.mean(axis=0)), angle, 1.0)
    bounds = np.array(
        [
            [-0.5, -0.5],
            [width - 0.5, -0.5],
            [width - 0.5, height - 0.5],
            [-0.5, height - 0.5],
        ]
    )
    rotated_bounds = transform_points(bounds, matrix)
    low, high = rotated_bounds.min(axis=0), rotated_bounds.max(axis=0)
    size = np.ceil(high - low - 1e-9).astype(int)
    matrix[:, 2] += -0.5 - low
    assert np.linalg.det(matrix[:, :2]) > 0
    result = cv2.warpAffine(
        image,
        matrix,
        tuple(size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    transformed = transform_points(q, matrix)
    direction = transformed[1] - transformed[0]
    assert direction[0] > 0 and abs(direction[1]) < 1e-6 * np.linalg.norm(direction)
    moved_bounds = transform_points(bounds, matrix)
    assert np.all(moved_bounds >= -0.50001) and np.all(
        moved_bounds <= size - 0.5 + 1e-5
    )
    return result, transformed, matrix, angle


def rotate_180(image, corners):
    height, width = image.shape[:2]
    matrix = np.array([[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0]])
    return cv2.rotate(image, cv2.ROTATE_180), transform_points(corners, matrix), matrix

