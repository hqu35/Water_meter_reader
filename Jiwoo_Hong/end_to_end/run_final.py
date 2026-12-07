"""Run the fixed two-worker pipeline on the merged 210-image evaluation archive."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
from zipfile import ZipFile

import torch

from .evaluate import decode_rgb, evaluate, load_examples, save_results
from .pipeline import DEFAULT_WORKER_A, ROOT, Checkpoints, load_pipeline

WORKER_B = "Reilly_Tom.reading_worker"
SUBSET_COUNTS = {"reviewed111": 111, "phase2test": 99}
SAMPLE = Path("Manus_Kumer/meter_photo.jpg")
FINAL_MANIFEST = "merged_e2e_dataset/manifest.json"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_final_manifest(manifest):
    records = json.loads(manifest.read_text(encoding="utf-8"))["records"]
    examples = load_examples(manifest, records_key="records", image_field="image",
                             reading_field="reading", source_id_field="original_image_id")
    subsets = Counter()
    for record, example in zip(records, examples, strict=True):
        match = re.fullmatch(r"images/(reviewed111|phase2test)__((?:train|test)\d+)\.png", example.image)
        if (match is None or match[2] != example.source_id
                or not re.fullmatch(r"[0-9]{5,6}", example.reading)):
            raise ValueError(f"Invalid final manifest row: {record['id']}")
        subsets[match[1]] += 1
    if (subsets != SUBSET_COUNTS or len({record["id"] for record in records}) != len(records)
            or len({example.source_id for example in examples}) != len(examples)):
        raise ValueError("Unexpected cohort sizes, duplicate manifest ID or duplicate original image ID")
    return records, examples


def evaluate_final(dataset_root, archive, output):
    manifest = dataset_root / "manifest.json"
    records, examples = load_final_manifest(manifest)
    archive_hash = sha256(archive)
    manifest_hash = sha256(manifest)
    image_hashes = {}
    with ZipFile(archive) as bundle:
        if hashlib.sha256(bundle.read(FINAL_MANIFEST)).hexdigest() != manifest_hash:
            raise ValueError("Extracted manifest differs from the supplied archive")
        for example in examples:
            image = dataset_root / example.image
            digest = hashlib.sha256(bundle.read(f"merged_e2e_dataset/{example.image}")).hexdigest()
            if image.is_file() and sha256(image) != digest:
                raise ValueError(f"Extracted file differs from the supplied archive: {example.image}")
            image_hashes[example.image] = digest

    torch.set_num_threads(3)
    paths = Checkpoints()
    checkpoint_info = {
        name: {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for name, path in vars(paths).items()
    }
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    pipeline = load_pipeline(WORKER_B, checkpoints=paths, device="cpu")
    from Manus_Kumer.register_worker import config as worker_a_config

    sample = pipeline.predict(decode_rgb((ROOT / SAMPLE).read_bytes()), debug=True)
    if sample.failure_stage is not None:
        raise RuntimeError(f"Repository sample failed at {sample.failure_stage}: {sample.error}")
    sample_shape = list(sample.debug["upright_register_rgb"].shape)
    print(f"Repository sample prediction: {sample.reading}; RGB crop {sample_shape}", flush=True)

    rows, summary = evaluate(pipeline, examples, dataset_root)
    for row, record in zip(rows, records, strict=True):
        row["manifest_id"] = record["id"]
        row["subset"] = Path(row["image"]).name.split("__", 1)[0]
        row["archived_image_sha256"] = image_hashes[row["image"]]
    raw_counts = Counter(image_hashes.values())
    reading_worker = pipeline.reading_worker
    config = {
        "repository_commit": git_commit,
        "workers": {"a": DEFAULT_WORKER_A, "b": WORKER_B},
        "worker_a": {"confidence": 0.25, "iou": 0.7, "imgsz": worker_a_config.CONFIG["imgsz"],
                     "crop_margin_fraction": worker_a_config.CONFIG["crop_margin_fraction"]},
        "worker_b": {"confidence": reading_worker.conf, "iou": reading_worker.iou,
                     "imgsz_override": reading_worker.imgsz,
                     "imgsz_effective": reading_worker.detector.predictor.args.imgsz},
        "checkpoints": checkpoint_info,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "package_versions": {name: version(name) for name in (
            "torch", "torchvision", "numpy", "Pillow", "opencv-python", "ultralytics", "timm",
        )},
        "image_decode": "Pillow ImageOps.exif_transpose, RGB uint8",
        "archive": {"name": archive.name, "sha256": archive_hash, "manifest_sha256": manifest_hash,
                    "rows": len(records), "unique_image_file_hashes": len(raw_counts)},
        "repository_sample": {"path": str(SAMPLE), "reading": sample.reading, "upright_shape": sample_shape},
    }
    save_results(rows, summary, output)
    (output / "evaluation_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, summary = evaluate_final(args.dataset_root, args.archive, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
