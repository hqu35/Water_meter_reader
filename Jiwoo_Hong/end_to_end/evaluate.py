"""Evaluate Task C using explicit manifest field mapping or a supplied adapter."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from importlib import import_module
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .pipeline import DEFAULT_WORKER_A, ROOT, Checkpoints, Prediction, load_pipeline
else:
    from pipeline import DEFAULT_WORKER_A, ROOT, Checkpoints, Prediction, load_pipeline


@dataclass(frozen=True)
class Example:
    image: str
    reading: str
    source_id: str | None = None


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text; preserve leading zeros")
    return value


def _field(row, key):
    # A literal CSV header takes precedence; dots also support nested JSON fields.
    if key in row:
        return row[key]
    for part in key.split("."):
        row = row[part]
    return row


def load_examples(path, *, image_field=None, reading_field=None, source_id_field=None,
                  records_key=None, adapter=None):
    """Adapters are callables (Path) -> iterable of Example, in manifest order."""
    path = Path(path)
    if adapter is not None:
        examples = list(adapter(path))
    else:
        if not image_field or not reading_field:
            raise ValueError("Specify image and reading fields, or provide a manifest adapter")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if path.suffix.lower() in (".csv", ".tsv"):
                rows = list(csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
            elif path.suffix.lower() == ".jsonl":
                rows = [json.loads(line) for line in stream if line.strip()]
            elif path.suffix.lower() == ".json":
                payload = json.load(stream)
                rows = _field(payload, records_key) if records_key else payload
                if not isinstance(rows, list):
                    raise ValueError("Pass --records-key for a nested JSON array, or use an adapter")
            else:
                raise ValueError("Unsupported manifest format; provide a manifest adapter")

        examples = []
        for index, row in enumerate(rows, 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("Expected a record object")
                source_id = _field(row, source_id_field) if source_id_field else None
                if isinstance(source_id, str):
                    source_id = source_id.strip() or None
                examples.append(Example(
                    _field(row, image_field), _field(row, reading_field),
                    source_id,
                ))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Manifest record {index}: {exc}") from exc

    if not examples:
        raise ValueError("The manifest contains no evaluation examples")
    for index, example in enumerate(examples, 1):
        if not isinstance(example, Example):
            raise TypeError(f"Manifest record {index}: expected an Example")
        _text(example.image, f"record {index} image")
        _text(example.reading, f"record {index} reading")
        if example.source_id is not None:
            _text(example.source_id, f"record {index} source ID")
    return examples


def decode_rgb(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)


def load_training_indexes(index_paths):
    """Read named, canonical CSV indexes with source_id and/or sha256 columns."""
    indexes = {}
    for name, path in index_paths.items():
        source_ids, hashes = set(), set()
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not set(reader.fieldnames or ()).intersection(("source_id", "sha256")):
                raise ValueError(f"{path}: expected a source_id or sha256 CSV column")
            for row in reader:
                source_id = (row.get("source_id") or "").strip()
                digest = (row.get("sha256") or "").strip().lower()
                if digest and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
                    raise ValueError(f"{path}: invalid SHA-256 on line {reader.line_num}")
                if source_id:
                    source_ids.add(source_id)
                if digest:
                    hashes.add(digest)
        indexes[name] = (source_ids, hashes)
    return indexes


def _image_path(images_root, relative_path):
    supplied = Path(relative_path)
    path = (images_root / supplied).resolve()
    if supplied.is_absolute() or not path.is_relative_to(images_root):
        raise ValueError("Image path must be relative to the image root")
    return path


def evaluate(pipeline, examples, images_root, *, training_indexes=None):
    images_root = Path(images_root).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"Image root is unavailable: {images_root}")
    indexes = training_indexes or {}
    outcomes = []
    for index, example in enumerate(examples, 1):
        image_hash = None
        try:
            payload = _image_path(images_root, example.image).read_bytes()
            if indexes:
                image_hash = hashlib.sha256(payload).hexdigest()
            rgb = decode_rgb(payload)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
            result = Prediction(failure_stage="input", error=f"{type(exc).__name__}: {exc}")
        else:
            result = pipeline.predict(rgb)

        overlap = {}
        for name, (ids, hashes) in indexes.items():
            kinds = []
            if example.source_id in ids:
                kinds.append("source_id")
            if image_hash in hashes:
                kinds.append("sha256")
            if kinds:
                overlap[name] = kinds
        exact = result.failure_stage is None and result.reading == example.reading
        outcomes.append({
            "index": index, "image": example.image, "source_id": example.source_id,
            "expected": example.reading, "predicted": result.reading,
            "failure_stage": result.failure_stage, "error": result.error,
            "exact_match": exact, "known_training_overlap": overlap,
        })

    if not outcomes:
        raise ValueError("There are no evaluation examples")
    failures = Counter(row["failure_stage"] for row in outcomes)
    matches = sum(row["exact_match"] for row in outcomes)
    summary = {
        "total_examples": len(outcomes), "exact_matches": matches,
        "exact_match_accuracy": matches / len(outcomes),
        "incorrect_readings": failures[None] - matches,
        "failure_counts": {
            name: failures[name] for name in ("input", "worker_a", "worker_b")
        },
        "training_overlap": {
            "status": "checked_against_supplied_indexes" if indexes else "not_checked",
            "examples_with_known_overlap": (
                sum(bool(row["known_training_overlap"]) for row in outcomes) if indexes else None
            ),
            "examples_with_source_id": sum(row["source_id"] is not None for row in outcomes),
            "matches_by_index": {
                name: sum(name in row["known_training_overlap"] for row in outcomes)
                for name in indexes
            },
        },
    }
    return outcomes, summary


def save_results(outcomes, summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in outcomes:
            stream.write(json.dumps(row) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def import_manifest_adapter(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("Adapter must be specified as module:function")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    adapter = getattr(import_module(module), name)
    if not callable(adapter):
        raise TypeError("Manifest adapter must be callable")
    return adapter


def _index_paths(specifications):
    result = {}
    for entry in specifications:
        label, separator, path = entry.partition("=")
        if not separator or not label or not path or label in result:
            raise ValueError("--training-index expects a unique LABEL=PATH")
        result[label] = path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-field")
    parser.add_argument("--reading-field")
    parser.add_argument("--source-id-field")
    parser.add_argument("--records-key", help="Path to the records array in a JSON object")
    parser.add_argument("--manifest-adapter", help="module:function accepting a manifest Path")
    parser.add_argument("--training-index", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--worker-a", default=DEFAULT_WORKER_A)
    parser.add_argument("--worker-b", required=True, help="Confirmed dotted reading_worker module")
    parser.add_argument("--device", default="cpu")
    for name in ("detection", "orientation", "localization", "recognition"):
        parser.add_argument(f"--{name}-weights", type=Path, default=getattr(Checkpoints(), name))
    args = parser.parse_args()
    examples = load_examples(
        args.manifest, image_field=args.image_field, reading_field=args.reading_field,
        source_id_field=args.source_id_field, records_key=args.records_key,
        adapter=import_manifest_adapter(args.manifest_adapter) if args.manifest_adapter else None,
    )
    indexes = load_training_indexes(_index_paths(args.training_index))
    checkpoints = Checkpoints(args.detection_weights, args.orientation_weights,
                              args.localization_weights, args.recognition_weights)
    pipeline = load_pipeline(args.worker_b, worker_a_module=args.worker_a,
                             checkpoints=checkpoints, device=args.device)
    results, summary = evaluate(pipeline, examples, args.images_root, training_indexes=indexes)
    save_results(results, summary, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
