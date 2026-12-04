"""Repository identity and the source inventory uploaded to Colab."""

from pathlib import Path
from .utils.io import sha256_file

PACKAGE_NAME = Path(__file__).resolve().parent.name
REPO = Path(__file__).resolve().parents[1]


def artifacts_dir(root):
    return Path(root) / "artifacts"


def source_files():
    return [
        REPO / "train.py",
        REPO / "convert_masks_to_yolo_obb.py",
        REPO / "configs/stage1_obb.json",
        REPO / "environment_setup/requirements-stage1.txt",
        REPO / "environment_setup/requirements-stage1-obb.txt",
        *sorted((REPO / PACKAGE_NAME).rglob("*.py")),
        *sorted((REPO / "register_detection").rglob("*.py")),
        *sorted((REPO / "register_rectification").rglob("*.py")),
        *sorted((REPO / "auxiliary").rglob("*.py")),
        *sorted((REPO / PACKAGE_NAME).rglob("*.html")),
    ]


def source_checksums():
    return {str(path.relative_to(REPO)): sha256_file(path) for path in source_files()}
