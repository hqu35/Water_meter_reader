"""Fine-tune the one-class register OBB model."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from stage1_python_worker import config as repository
from stage1_python_worker.utils.io import read_json, sha256_file, write_json
from stage1_python_worker.obb import config
from stage1_python_worker.obb.data import validate_dataset



def verify_gpu(run_root: Path) -> None:
    """Require a T4 and compare a minimal CUDA matrix product against CPU."""
    import torch

    assert torch.cuda.is_available(), (
        "CUDA unavailable; CPU fallback is intentionally disabled"
    )
    gpu_name = torch.cuda.get_device_name(0)
    assert "T4" in gpu_name, gpu_name
    cpu_matrix = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    gpu_product = cpu_matrix.cuda() @ cpu_matrix.cuda().T
    torch.cuda.synchronize()
    assert torch.allclose(
        gpu_product.cpu(), cpu_matrix @ cpu_matrix.T, rtol=1e-5, atol=1e-3
    )
    report = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version,
        "cuda_matmul_passed": True,
        "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(repository.artifacts_dir(run_root) / "gpu.json", report)
    print(json.dumps(report, indent=2))


def report_completed_epoch(trainer) -> None:
    """Emit the existing log marker used to monitor background Colab training."""
    print("STAGE1_EPOCH", trainer.epoch + 1, flush=True)


def normalize_checkpoint(path: Path) -> dict:
    """Round-trip and compare model/EMA tensors before replacing one checkpoint."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    original_states = {}
    for slot in ["model", "ema"]:
        model = checkpoint.get(slot)
        if model is None:
            continue
        assert len(model.names) == 1, "Unexpected class count"
        original_states[slot] = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }
        model.names = {0: "register"}

    before_sha256 = sha256_file(path)
    temporary_path = path.with_suffix(".metadata.tmp")
    torch.save(checkpoint, temporary_path)
    restored = torch.load(temporary_path, map_location="cpu", weights_only=False)
    for slot, state in original_states.items():
        assert restored[slot].names == {0: "register"}
        for name, tensor in state.items():
            assert torch.equal(tensor, restored[slot].state_dict()[name]), (
                "Tensor changed",
                path,
                name,
            )
    temporary_path.replace(path)
    return {
        "file": str(path),
        "before_sha256": before_sha256,
        "after_sha256": sha256_file(path),
        "all_model_tensors_identical": True,
        "names": {0: "register"},
    }


def normalize_checkpoints(run_root: Path) -> None:
    """Replace the framework's generic 'item' name, preserving optimizer/weights."""
    artifacts = repository.artifacts_dir(run_root)
    completed = read_json(artifacts / "training_complete.json")
    weights_dir = Path(completed["save_dir"]) / "weights"
    reports = [normalize_checkpoint(path) for path in sorted(weights_dir.glob("*.pt"))]
    write_json(
        artifacts / "checkpoint_class_names.json",
        {
            "reason": "Normalize framework single_cls display name item to register; no retraining or tensor changes",
            "source_sha256": sha256_file(__file__),
            "checkpoints": reports,
        },
    )
    print("CHECKPOINT_CLASS_NAMES_VERIFIED", len(reports), flush=True)


def training_arguments(root):
    """Keep all numerical training and augmentation settings explicit."""
    settings = config.CONFIG
    return {
        "task": "obb",
        "data": str(config.write_yaml(root)),
        **{
            key: settings[key]
            for key in [
                "epochs",
                "imgsz",
                "batch",
                "workers",
                "seed",
                "optimizer",
                "lr0",
                "warmup_bias_lr",
                "warmup_epochs",
                "patience",
            ]
        },
        "device": 0,
        "deterministic": True,
        "project": str(root / "artifacts/runs"),
        "name": "register_yolo11n_obb",
        "exist_ok": False,
        "pretrained": True,
        "amp": False,
        "cache": False,
        "plots": True,
        "save": True,
        "save_period": 5,
        "single_cls": True,
        **{
            key: 0.0
            for key in [
                "mosaic",
                "mixup",
                "cutmix",
                "copy_paste",
                "erasing",
                "fliplr",
                "flipud",
                "degrees",
                "translate",
                "scale",
                "shear",
                "perspective",
                "hsv_h",
                "hsv_s",
                "hsv_v",
            ]
        },
        "close_mosaic": 0,
    }


def train(root):
    artifacts = root / "artifacts"
    if (artifacts / "training_config.json").exists():
        raise FileExistsError("Use a fresh run root for another experiment")
    validate_dataset(root, splits=("train", "val"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["YOLO_CONFIG_DIR"] = str(root / "ultralytics-settings")
    verify_gpu(root)
    import ultralytics
    from ultralytics import YOLO

    assert ultralytics.__version__ == "8.4.0"
    write_json(artifacts / "training_config.json", config.CONFIG)
    (artifacts / "pip-freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    model = YOLO(config.CONFIG["model"], task="obb")
    assert model.task == "obb"
    model.add_callback("on_train_epoch_end", report_completed_epoch)
    write_json(
        artifacts / "pretrained.json",
        {"model": config.CONFIG["model"], "sha256": sha256_file(model.ckpt_path)},
    )
    checksums = repository.source_checksums()
    write_json(artifacts / "source_checksums.json", checksums)
    result = model.train(**training_arguments(root))
    write_json(
        artifacts / "training_complete.json",
        {
            "task": "obb",
            "save_dir": str(model.trainer.save_dir),
            "best": str(model.trainer.best),
            "last": str(model.trainer.last),
            "metrics": result.results_dict,
        },
    )
    normalize_checkpoints(root)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train the Stage I OBB model")
    parser.add_argument("--root", type=Path, default=config.default_root())
    args = parser.parse_args()
    train(args.root)


if __name__ == "__main__":
    main()
