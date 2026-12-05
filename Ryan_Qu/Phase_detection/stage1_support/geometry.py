"""Pixel-edge rectangles and orientation-preserving register rectification."""

import cv2
import numpy as np


def ordered_corners(points):
    """Clockwise in image coordinates, long edge first, directed right/down.

    Corner zero is the local top-left, not necessarily the image's topmost point.
    This fixes winding and a deterministic 180-degree convention, not text polarity.
    """
    points = np.asarray(points, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite corners")
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    candidates = []
    for index in range(4):
        q = np.roll(points, -index, axis=0)
        u, v = q[1] - q[0], q[2] - q[1]
        width, height = np.linalg.norm(u), np.linalg.norm(v)
        if min(width, height) < 1e-7:
            continue
        if width + 1e-4 < height:
            continue
        if u[0] < -1e-6 or (abs(u[0]) <= 1e-6 and u[1] < 0):
            continue
        candidates.append((abs(np.arctan2(u[1], u[0])), q))
    if not candidates:
        raise ValueError("Degenerate rectangle")
    q = min(candidates, key=lambda pair: pair[0])[1]
    u, v = q[1] - q[0], q[2] - q[1]
    if u[0] * v[1] - u[1] * v[0] <= 0:
        raise ValueError("Corners must have positive winding")
    if abs(np.dot(u, v)) > 1e-4 * np.linalg.norm(u) * np.linalg.norm(v):
        raise ValueError("Corners are not rectangular")
    if not np.allclose(q[0] + q[2], q[1] + q[3], atol=1e-3):
        raise ValueError("Corners are not a parallelogram")
    return q


def rectangle_from_mask(mask):
    """Fit all foreground pixel cells, including isolated/boundary pixels.

    A pixel (x,y) occupies [x,x+1] x [y,y+1]. Expanding the foreground hull
    by the unit square avoids clipping the last row/column or a one-pixel mask.
    """
    foreground = np.asarray(mask) != 0
    if foreground.ndim != 2:
        raise ValueError("Expected a two-dimensional mask")
    y, x = np.nonzero(foreground)
    if not len(x):
        raise ValueError("Empty foreground mask")
    centers = np.column_stack([x, y]).astype(np.float32)
    hull = cv2.convexHull(centers).reshape(-1, 2)
    offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    cells = (hull[:, None, :] + offsets).reshape(-1, 2)
    return ordered_corners(cv2.boxPoints(cv2.minAreaRect(cells)))


def mask_is_covered(mask, corners, tolerance=2e-3):
    """Check all four cell corners of the foreground convex hull, not just centers."""
    y, x = np.nonzero(np.asarray(mask))
    if not len(x):
        return False
    hull = cv2.convexHull(np.column_stack([x, y]).astype(np.float32)).reshape(-1, 2)
    cells = (hull[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])).reshape(
        -1, 2
    )
    q = ordered_corners(corners)
    for start, end in zip(q, np.roll(q, -1, axis=0)):
        edge = end - start
        delta = cells - start
        distance = (edge[0] * delta[:, 1] - edge[1] * delta[:, 0]) / np.linalg.norm(
            edge
        )
        if distance.min() < -tolerance:
            return False
    return True



def rotated_iou(first, second):
    """Exact polygon IoU via float64 convex clipping (no enclosing-box approximation).

    Avoid float32 intersectConvexConvex instability for almost coincident edges.
    """
    first, second = ordered_corners(first), ordered_corners(second)
    polygon = list(first)
    for start, end in zip(second, np.roll(second, -1, axis=0)):
        edge = end - start

        def distance(point):
            delta = point - start
            return edge[0] * delta[1] - edge[1] * delta[0]

        previous = polygon[-1] if polygon else None
        clipped = []
        for current in polygon:
            old_distance, new_distance = distance(previous), distance(current)
            old_inside, new_inside = old_distance >= 0, new_distance >= 0
            if old_inside != new_inside:
                fraction = old_distance / (old_distance - new_distance)
                clipped.append(previous + fraction * (current - previous))
            if new_inside:
                clipped.append(current)
            previous = current
        polygon = clipped

    def area(points):
        if len(points) < 3:
            return 0.0
        points = np.asarray(points) - np.asarray(points).mean(axis=0)
        return (
            abs(
                float(
                    np.sum(
                        points[:, 0] * np.roll(points[:, 1], -1)
                        - points[:, 1] * np.roll(points[:, 0], -1)
                    )
                )
            )
            / 2
        )

    intersection = area(polygon)
    union = area(first) + area(second) - intersection
    return float(np.clip(intersection / union, 0, 1)) if union > 0 else 0.0
