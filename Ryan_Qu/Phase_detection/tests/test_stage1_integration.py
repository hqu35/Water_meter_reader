"""Geometry and orientation invariants for the independent Stage I integration."""

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from unittest.mock import patch

import cv2
import numpy as np

from register_rectification.rectify_and_crop import aligned_crop
from stage1_python_worker.obb.full_image_rectification import (
    rectify_full_image,
    rotate_180,
    transform_points,
)


class FullImageGeometryTests(unittest.TestCase):
    def test_angles_and_180_preserve_image_and_register(self):
        for angle in (0, 45, 89, 90, 92, 135, 179):
            with self.subTest(angle=angle):
                image = np.full((360, 420, 3), 255, np.uint8)
                rectangle = cv2.boxPoints(((210, 180), (150, 50), angle))
                # Asymmetric markers reveal left-right reflection and clipped content.
                for pt, color in zip(
                    rectangle, ((255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0))
                ):
                    cv2.circle(image, tuple(np.round(pt).astype(int)), 6, color, -1)
                cv2.circle(image, (12, 12), 5, (0, 0, 0), -1)
                cv2.circle(image, (407, 347), 5, (0, 0, 0), -1)
                rotated, points, matrix, _ = rectify_full_image(image, rectangle)
                self.assertGreater(np.linalg.det(matrix[:, :2]), 0.99)
                edge = points[1] - points[0]
                self.assertLess(abs(edge[1]), 1e-5)
                np.testing.assert_allclose(
                    transform_points(rectangle, matrix).mean(axis=0),
                    points.mean(axis=0),
                    atol=1e-6,
                )
                final, final_points, flip = rotate_180(rotated, points)
                np.testing.assert_allclose(final_points, transform_points(points, flip))
                np.testing.assert_array_equal(final, rotated[::-1, ::-1])
                crop, _ = aligned_crop(final, final_points, 0.03)
                self.assertGreater(crop.shape[1], crop.shape[0])
                for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)):
                    self.assertGreater(
                        np.count_nonzero(
                            np.linalg.norm(crop.astype(int) - color, axis=2) < 70
                        ),
                        2,
                    )
                for pt in ((12, 12), (407, 347)):
                    x, y = np.round(transform_points([pt], matrix)[0]).astype(int)
                    self.assertLess(np.mean(rotated[y, x]), 100)

    def test_double_rotation_round_trip(self):
        image = np.arange(9 * 13 * 3, dtype=np.uint8).reshape(9, 13, 3)
        points = np.array([[2.0, 2.0], [10.0, 2.0], [10.0, 5.0], [2.0, 5.0]])
        flipped, p, _ = rotate_180(image, points)
        original, recovered, _ = rotate_180(flipped, p)
        np.testing.assert_array_equal(original, image)
        np.testing.assert_allclose(recovered, points)



if __name__ == "__main__":
    unittest.main()
