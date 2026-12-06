"""Check register_worker.py. Run from your own directory in the repository:

    python verify_register_worker.py meter_photo.jpg [more_photos.jpg ...]

Saves each upright crop as <photo name>_register.png for you to look at.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from register_worker import RYAN_QU, RegisterWorker, aligned_crop, rectify_full_image


def check_shared_long_axis():
    """Both branches must map the register's axes the same way: no flip or mirror."""
    image = np.zeros((480, 640, 3), np.uint8)
    for angle in range(0, 360, 15):
        theta = np.radians(angle)
        u = np.array([np.cos(theta), np.sin(theta)])
        v = np.array([-u[1], u[0]])
        corners = [
            [320, 240] + a * 100 * u + b * 30 * v
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        _, report = aligned_crop(image, corners)
        _, _, full_matrix, _ = rectify_full_image(image, corners)
        crop_matrix = np.array(report["source_edge_to_crop_edge"])

        # The crop transform is affine for a rectangle, so compare linear parts.
        relative = crop_matrix[:2, :2] @ np.linalg.inv(full_matrix[:, :2])
        assert relative[0, 0] > 0 and relative[1, 1] > 0, angle
        assert np.allclose(relative[[0, 1], [1, 0]], 0, atol=1e-4), angle


def main(photo_paths):
    check_shared_long_axis()
    print("PASS: crop and full image share the same directed long axis")

    worker = RegisterWorker(
        RYAN_QU / "Phase_detection/Detection_Model_Weight/best.pt",
        RYAN_QU / "Phase_orientation_classifier/Orientation_Weight/best.pt",
        "cpu",
    )

    blank = np.zeros((640, 640, 3), np.uint8)
    assert worker.predict(blank) is None
    print("PASS: failure case (blank image) returned None")

    for photo_path in map(Path, photo_paths):
        with Image.open(photo_path) as photo:
            image = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
        crop = worker.predict(image)
        assert crop is not None, f"No register returned for {photo_path}"
        assert crop.dtype == np.uint8 and crop.ndim == 3 and crop.shape[2] == 3
        output_path = f"{photo_path.stem}_register.png"
        Image.fromarray(crop).save(output_path)
        print(f"PASS: {photo_path.name} -> {output_path} {crop.shape}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])