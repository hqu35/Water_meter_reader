"""Audit source provenance and render the final report artifacts from saved predictions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from .evaluate import save_results
from .pipeline import ROOT
from .run_final import sha256

STAGE1_MANIFEST = Path("Ryan_Qu/Phase_detection/Dataset_Manifest/stage1_original_selection.json")
SPLITS = ("train", "val", "test")
SUBSETS = ("reviewed111", "phase2test")
OUTCOMES = (
    ("exact_matches", "Exact match", "#11766c"),
    ("incorrect_readings", "Wrong reading", "#c17329"),
    ("worker_a", "Worker A failure", "#67559a"),
    ("worker_b", "Worker B failure", "#ac4565"),
    ("input", "Input failure", "#727986"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def recognition_source(register_id):
    digits, split, basename = re.fullmatch(r"([56])d_(train|test)_((?:train|test)\d+)",
                                          register_id).groups()
    return f"recognition/recognition_{digits}-digit/{split}/{digits}-digit_{split}_img/{basename}.jpg"


def image_digests(payload):
    file_hash = hashlib.sha256(payload).hexdigest()
    with Image.open(io.BytesIO(payload)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
    return file_hash, pixels


def audit(rows, stage3_archive, dryad_archive, training_run):
    stage3, manifest_hashes = {}, {}
    with ZipFile(stage3_archive) as archive:
        for split in SPLITS:
            data = archive.read(f"stage_recognition_shared_dataset/{split}.json")
            manifest_hashes[split] = hashlib.sha256(data).hexdigest()
            for register in json.loads(data):
                register_id = register["id"]
                if register_id in stage3:
                    raise ValueError(f"Duplicate Stage III register ID: {register_id}")
                stage3[register_id] = (split, register["reading"])

    stage3_hash = sha256(stage3_archive)
    with ZipFile(training_run) as archive:
        prefix = "runs/mps-pretrained-full-5ep"
        original = json.loads(archive.read(f"{prefix}/config.json"))
        if stage3_hash != original["archive_sha256"] or manifest_hashes != original["split_sha256"]:
            raise ValueError("Stage III dataset hashes differ from the original run configuration")
        with archive.open(f"{prefix}/best_model.pt") as model:
            original_model_hash = hashlib.file_digest(model, "sha256").hexdigest()

    # Independently check whether a linked recognition JPG duplicates a train/validation JPG
    # under another recognition ID. Full-photo IDs belong to a different namespace.
    reviewed = [row for row in rows if row["subset"] == "reviewed111"]
    search = {}
    train_val_matches = defaultdict(list)
    paths_examined = Counter()
    with ZipFile(dryad_archive) as archive:
        for row in reviewed:
            register_id = row["manifest_id"].removeprefix("dryad__")
            search[register_id] = image_digests(archive.read(recognition_source(register_id)))
        file_probes = {pair[0] for pair in search.values()}
        pixel_probes = {pair[1] for pair in search.values()}
        for register_id, (split, _) in stage3.items():
            if split not in {"train", "val"}:
                continue
            file_hash, pixels = image_digests(archive.read(recognition_source(register_id)))
            paths_examined[split] += 1
            if file_hash in file_probes:
                train_val_matches[file_hash].append((register_id, split, "jpg_sha256"))
            if pixels in pixel_probes:
                train_val_matches[pixels].append((register_id, split, "decoded_rgb_sha256"))

    stage1 = ROOT / STAGE1_MANIFEST
    by_file_hash = defaultdict(list)
    for record in read_json(stage1)["records"]:
        by_file_hash[record["image_sha256"]].append(record)

    for row in rows:
        row["known_training_overlap"] = {}
        matches = by_file_hash[row["archived_image_sha256"]]
        row["stage1_detection_matches"] = [
            {"source_id": Path(record["source_image"]).stem, "split": record["split"]}
            for record in matches
        ]
        if any(record["split"] == "train" for record in matches):
            row["known_training_overlap"]["stage1_detector"] = ["original_file_sha256"]

        if row["subset"] == "phase2test":
            row["stage3_provenance"] = {"status": "no_recognition_source_id"}
            continue
        register_id = row["manifest_id"].removeprefix("dryad__")
        split, reading = stage3.get(register_id, (None, None))
        row["stage3_provenance"] = {
            "status": split or "absent_from_all_stage3_splits",
            "register_id": register_id,
            "recognition_jpg": recognition_source(register_id),
            "stage3_reading": reading,
            "train_val_jpg_matches": [
                {"register_id": match, "split": group, "method": method}
                for digest in search[register_id]
                for match, group, method in train_val_matches[digest]
            ],
        }
        training_evidence = {item["method"] for item in row["stage3_provenance"]["train_val_jpg_matches"]
                             if item["split"] == "train"}
        if split == "train":
            training_evidence.add("recognition_register_id")
        if training_evidence:
            row["known_training_overlap"]["stage3_recognizer"] = sorted(training_evidence)

    return {
        "stage1_selection_manifest": str(STAGE1_MANIFEST),
        "stage1_selection_manifest_sha256": sha256(stage1),
        "stage3_dataset_sha256": stage3_hash,
        "stage3_split_manifest_sha256": manifest_hashes,
        "stage3_manifest_counts": Counter(split for split, _ in stage3.values()),
        "stage3_train_val_original_jpgs_compared": paths_examined,
        "dryad_recognition_archive_sha256": sha256(dryad_archive),
        "original_training_bundle_sha256": sha256(training_run),
        "original_stage3_best_model_sha256": original_model_hash,
    }


def tally(rows):
    failures = Counter(row["failure_stage"] for row in rows)
    exact = sum(row["exact_match"] for row in rows)
    return {
        "total_examples": len(rows),
        "exact_matches": exact,
        "exact_match_accuracy": exact / len(rows),
        "incorrect_readings": failures[None] - exact,
        "failure_counts": {stage: failures[stage] for stage in ("input", "worker_a", "worker_b")},
    }


def stage1_overlap_sensitivity(rows):
    """Recalculate exact match on saved rows using the Stage I file-hash audit."""
    groups = {"overall": rows, **{subset: [row for row in rows if row["subset"] == subset]
                                 for subset in SUBSETS}}
    scenarios = {
        "exclude_training": {"train"},
        "exclude_validation": {"val"},
        "exclude_training_and_validation": {"train", "val"},
    }
    result = {}
    for group, group_rows in groups.items():
        splits_by_id = {
            row["manifest_id"]: {match["split"] for match in row["stage1_detection_matches"]}
            for row in group_rows
        }
        if len(splits_by_id) != len(group_rows):
            raise ValueError("Duplicate evaluation manifest IDs")
        result[group] = {
            "matched_both_training_and_validation": sum(
                {"train", "val"} <= splits for splits in splits_by_id.values()
            ),
        }
        for scenario, excluded_splits in scenarios.items():
            excluded_ids = {image_id for image_id, splits in splits_by_id.items()
                            if excluded_splits & splits}
            retained = [row for row in group_rows if row["manifest_id"] not in excluded_ids]
            result[group][scenario] = {
                "excluded_images": len(excluded_ids),
                "excluded_exact_matches": sum(row["exact_match"] for row in group_rows
                                              if row["manifest_id"] in excluded_ids),
                **tally(retained),
            }
    return result


def cohort_audit(rows):
    return {
        "stage1_exact_file_matches_by_split": dict(Counter(
            split for row in rows
            for split in {item["split"] for item in row["stage1_detection_matches"]}
        )),
        "stage3_source_join": dict(Counter(row["stage3_provenance"]["status"] for row in rows)),
        "stage3_confirmed_training_overlap": sum(
            "stage3_recognizer" in row["known_training_overlap"] for row in rows
        ),
        "stage3_exact_training_jpg_matches": sum(
            any(match["split"] == "train" for match in row["stage3_provenance"].get("train_val_jpg_matches", []))
            for row in rows
        ),
        "stage3_exact_validation_jpg_matches": sum(
            any(match["split"] == "val" for match in row["stage3_provenance"].get("train_val_jpg_matches", []))
            for row in rows
        ),
        "stage3_manifest_reading_differences": sum(
            row["stage3_provenance"].get("stage3_reading") not in (None, row["expected"]) for row in rows
        ),
    }


def selected_examples(groups):
    examples = []
    for subset in SUBSETS:
        rows = groups[subset]
        for status in ("exact match", "wrong reading", "worker_a", "worker_b", "input"):
            examples.extend([
                {**{key: row[key] for key in ("manifest_id", "image", "subset", "expected",
                                               "predicted", "error")}, "outcome": status}
                for row in rows
                if (row["failure_stage"] or ("exact match" if row["exact_match"] else "wrong reading")) == status
            ][:1])
    return examples


def render_figures(summary, examples, output):
    fig, ax = plt.subplots(figsize=(8.2, 3.5), layout="constrained")
    groups = ("overall", *SUBSETS)
    for position, group in enumerate(groups):
        result = summary[group]
        values = result | result["failure_counts"]
        total = result["total_examples"]
        start = 0
        for field, label, color in OUTCOMES:
            percent = values[field] * 100 / total
            ax.barh(position, percent, left=start, color=color, label=label if position == 0 else None)
            if field == "exact_matches":
                ax.text(2, position, f"{values[field]}/{total} exact  ·  {percent:.1f}%",
                        color="white", va="center", fontweight="bold")
            start += percent
    ax.set_yticks(range(len(groups)), ("Overall", *SUBSETS))
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Share of manifest images (%)", title="End-to-end exact match and failure breakdown")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output / "end_to_end_outcomes.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 3.0), layout="constrained")
    ax.axis("off")
    ax.set_title("Representative end-to-end outputs", loc="left", fontweight="bold", pad=12)
    data = [[Path(row["image"]).stem, row["expected"], row["predicted"] or "—",
             row["outcome"].replace("worker_", "Worker ").replace("Worker b", "Worker B")]
            for row in examples]
    table = ax.table(cellText=data, colLabels=("Image ID", "Expected", "Predicted", "Outcome"),
                     colWidths=(0.45, 0.16, 0.16, 0.23), cellLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.65)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#143e4d" if row == 0 else ("#eef4f6" if row % 2 else "#f8fafb"))
        if row == 0:
            cell.set_text_props(color="white", weight="bold", ha="left")
    fig.savefig(output / "representative_outputs.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inference-output", type=Path)
    inputs.add_argument("--saved-predictions", type=Path,
                        help="Audited predictions.jsonl for Stage I overlap sensitivity only")
    parser.add_argument("--stage3-archive", type=Path)
    parser.add_argument("--dryad-recognition-archive", type=Path)
    parser.add_argument("--original-training-bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.saved_predictions is not None:
        rows = [json.loads(line) for line in args.saved_predictions.read_text(encoding="utf-8").splitlines()]
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "stage1_overlap_sensitivity.json", stage1_overlap_sensitivity(rows))
        return
    if None in (args.stage3_archive, args.dryad_recognition_archive, args.original_training_bundle):
        parser.error("--inference-output requires all three audit archives")
    raw = args.inference_output
    rows = [json.loads(line) for line in (raw / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    config = read_json(raw / "evaluation_config.json")
    groups = {"overall": rows, **{subset: [row for row in rows if row["subset"] == subset]
                                 for subset in SUBSETS}}
    overall = tally(rows)
    previous = read_json(raw / "summary.json")
    if any(overall[key] != previous[key] for key in overall):
        raise ValueError("Raw prediction counts differ from the inference summary")
    evidence = audit(rows, args.stage3_archive, args.dryad_recognition_archive, args.original_training_bundle)
    if evidence["original_stage3_best_model_sha256"] != config["checkpoints"]["recognition"]["sha256"]:
        raise ValueError("Recognition checkpoint does not match the original run")
    summary = {group: tally(group_rows) for group, group_rows in groups.items()}
    summary["overlap_audit"] = {group: cohort_audit(group_rows) for group, group_rows in groups.items()}
    config["overlap_sources"] = evidence
    config["report_package_versions"] = {"matplotlib": version("matplotlib")}
    examples = selected_examples(groups)
    save_results(rows, summary, args.output)
    write_json(args.output / "evaluation_config.json", config)
    write_json(args.output / "representative_outputs.json", examples)
    write_json(args.output / "stage1_overlap_sensitivity.json", stage1_overlap_sensitivity(rows))
    render_figures(summary, examples, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
