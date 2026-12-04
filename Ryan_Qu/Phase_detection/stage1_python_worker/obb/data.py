"""Check prepared image and label inventories before training or evaluation."""

from pathlib import Path

from ..utils.io import read_json
from . import config

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = set(
    "avif bmp dng heic heif jp2 jpeg jpg mpo png tif tiff webp".split()
)


def validate_dataset(root, splits=SPLITS):
    """Check that YOLO will see the intended images and their label files."""
    data = config.dataset_dir(root)
    manifest = read_json(config.metadata_dir(root) / "split_manifest.json")
    for split in splits:
        folder = data / "images" / split
        files = {r["image_file"] for r in manifest["records"] if r["split"] == split}
        images = {
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file() and p.suffix[1:].lower() in IMAGE_SUFFIXES
        }
        if not files or images != files:
            raise ValueError(
                f"Image inventory mismatch in {folder}: "
                f"missing={sorted(files - images)[:5]}; extra={sorted(images - files)[:5]}"
            )
        for image in files:
            label = data / "labels" / split / Path(image).with_suffix(".txt")
            if not label.is_file() or not label.stat().st_size:
                raise ValueError(f"Missing or empty label: {label}")
    return manifest
