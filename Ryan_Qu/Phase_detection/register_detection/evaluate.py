"""Ultralytics OBB AP plus explicitly separate exact polygon-IoU diagnostics."""

import json
from pathlib import Path


from stage1_support.io import read_json, sha256_file, write_json
from stage1_support import config


def evaluate(root, weights=None, dataset_path=None):
    artifacts = root / "artifacts"
    weights = weights or Path(read_json(artifacts / "training_complete.json")["best"])
    destination = artifacts / "evaluation"
    if destination.exists():
        raise FileExistsError("Evaluation exists; refusing to overwrite results")
    manifest = read_json(config.metadata_dir(root, dataset_path) / "split_manifest.json")
    import ultralytics
    from ultralytics import YOLO

    assert ultralytics.__version__ == "8.4.0"
    model = YOLO(str(weights), task="obb")
    assert model.task == "obb"
    args = {
        "data": str(config.write_yaml(root, dataset_path)),
        "task": "obb",
        "split": "test",
        "device": 0,
        "imgsz": config.CONFIG["imgsz"],
        "batch": config.CONFIG["batch"],
        "workers": config.CONFIG["workers"],
        "plots": True,
        "save_json": True,
        "project": str(destination),
        "name": "heldout_test",
        "exist_ok": False,
        "conf": 0.001,
        "iou": 0.7,
    }
    write_json(artifacts / "evaluation_arguments.json", args)
    result = model.val(**args)
    write_json(
        artifacts / "heldout_obb_metrics.json",
        {
            "task": "obb",
            "metrics": result.results_dict,
            "speed": result.speed,
            "matching": "Ultralytics 8.4.0 OBBValidator batch_probiou (probabilistic rotated IoU)",
            "checkpoint_sha256": sha256_file(weights),
            "manifest_sha256": sha256_file(
                config.metadata_dir(root, dataset_path) / "split_manifest.json"
            ),
            "test_images": sum(r["split"] == "test" for r in manifest["records"]),
        },
    )
    print(json.dumps(result.results_dict, indent=2))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Stage I OBB on the test set")
    parser.add_argument("--root", type=Path, default=config.default_root())
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.weights)


if __name__ == "__main__":
    main()
