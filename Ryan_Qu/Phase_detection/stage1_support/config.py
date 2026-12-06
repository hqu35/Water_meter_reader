"""Repository identity and the source inventory uploaded to Colab."""

from pathlib import Path
from .io import read_json, sha256_file

PACKAGE_NAME = Path(__file__).resolve().parent.name
REPO = Path(__file__).resolve().parents[1]


def artifacts_dir(root):
    return Path(root) / "artifacts"


def source_files():
    return [
        REPO / "configs/stage1_obb.json",
        REPO / "environment_setup/requirements-stage1.txt",
        REPO / "environment_setup/requirements-stage1-obb.txt",
        *sorted((REPO / PACKAGE_NAME).rglob("*.py")),
        *sorted((REPO / "register_detection_reproduce").rglob("*.py")),
        *sorted((REPO / "register_rectification").rglob("*.py")),
        *sorted((REPO / PACKAGE_NAME).rglob("*.html")),
    ]


def source_checksums():
    return {str(path.relative_to(REPO)): sha256_file(path) for path in source_files()}


CONFIG_PATH = REPO / "configs/stage1_obb.json"
CONFIG = read_json(CONFIG_PATH)


def default_root():
    return REPO / "outputs/stage1_obb"


def dataset_dir(root, dataset_path=None):
    if dataset_path is not None:
        return Path(dataset_path)
    return REPO.parent / "shared_dataset/dryad_word_wheel/stage1_yolo_obb"


def metadata_dir(root, dataset_path=None):
    return dataset_dir(root, dataset_path) / "metadata"


def write_yaml(root, dataset_path=None):
    import yaml

    data = dataset_dir(root, dataset_path)
    path = data / "data.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "path": str(data.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "register"},
            },
            sort_keys=False,
        )
    )
    return path


def source_archive_path(root):
    return (
        REPO.parent / "shared_dataset/dryad_word_wheel/raw"
        / "Word-Wheel_Water_Meter_Dataset.zip"
    )


def source_selection_path(root):
    return REPO / "Dataset_Manifest/stage1_original_selection.json"
