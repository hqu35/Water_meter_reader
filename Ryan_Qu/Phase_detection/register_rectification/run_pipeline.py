"""Detect a register, then save its horizontal rectified crop."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from register_detection.inference import predict
from register_rectification.rectify_and_crop import aligned_crop
from stage1_python_worker.obb import config
from stage1_python_worker.utils.io import write_json


def run_pipeline(weights, image_path, output, device="cpu", confidence=0.25):
    report = predict(weights, image_path, output, device, confidence)
    report["crop"] = None
    if report["detections"]:
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("RGB"))
        crop, geometry = aligned_crop(
            pixels, report["detections"][0]["corners_xy"],
            config.CONFIG["crop_margin_fraction"],
        )
        Image.fromarray(crop).save(output / "register_crop.png")
        report["crop"] = {"file": "register_crop.png", **geometry}
    write_json(output / "prediction.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    run_pipeline(args.weights, args.image, args.output, args.device, args.confidence)


if __name__ == "__main__":
    main()
