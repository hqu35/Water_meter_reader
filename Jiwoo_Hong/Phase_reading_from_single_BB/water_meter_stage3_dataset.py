"""Stage III water-meter recognition dataset and variable-length collation.

Usage:
    python water_meter_stage3_dataset.py /path/to/stage_recognition_shared_dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATASET_FOLDER = "stage_recognition_shared_dataset"
IGNORE_INDEX = -100


def extract_dataset(archive: Path, destination: Path) -> Path:
    with ZipFile(archive) as zipped:
        seen = set()
        for member in zipped.infolist():
            path = Path(member.filename)
            if (
                not path.parts or path.parts[0] != DATASET_FOLDER
                or ".." in path.parts or PureWindowsPath(member.filename).drive
                or chr(92) in member.filename or path in seen
            ):
                raise ValueError(f"Unexpected archive member: {member.filename}")
            seen.add(path)
        zipped.extractall(destination)
    return destination / DATASET_FOLDER


# The proposed backbone uses ImageNet-pretrained ResNet-18.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


class WaterMeterDataset(Dataset):
    """One dataset element = one full register (5 or 6 digit crops)."""

    def __init__(self, root: str | Path, split: str, transform=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.root = Path(root)
        self.split = split
        self.transform = transform if transform is not None else IMAGE_TRANSFORM
        with (self.root / f"{split}.json").open(encoding="utf-8") as f:
            self.records = json.load(f)
        if not isinstance(self.records, list) or not self.records:
            raise ValueError(f"Expected a nonempty list in {split}.json")
        self.ids = set()
        for record in self.records:
            register_id = record["id"]
            reading = record["reading"]
            n = record["digit_count"]
            if (
                not isinstance(register_id, str) or not register_id or not all(
                    ch.isascii() and (ch.isalnum() or ch in "_-") for ch in register_id
                ) or register_id in self.ids
            ):
                raise ValueError(f"Invalid or duplicate register ID in {split}: {register_id!r}")
            self.ids.add(register_id)
            if (
                type(n) is not int or n not in (5, 6) or not isinstance(reading, str)
                or len(reading) != n or not reading.isascii() or not reading.isdigit()
                or record["half_word"] not in (0, 1)
            ):
                raise ValueError(f"Invalid metadata for {split}/{register_id}: {record}")
            expected_crops = {f"{position}.png" for position in range(n)}
            actual_crops = {path.name for path in (self.root / split / register_id).glob("*.png")}
            if actual_crops != expected_crops:
                raise ValueError(f"Unexpected crop set for {split}/{register_id}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        reading = record["reading"]
        n = record["digit_count"]
        directory = self.root / self.split / record["id"]
        crops = []
        for digit_index in range(n):
            with Image.open(directory / f"{digit_index}.png") as im:
                if im.size != (32, 64):
                    raise ValueError(f"Unexpected image size for {record['id']}/{digit_index}.png: {im.size}")
                crop = self.transform(im.convert("RGB"))
            crops.append(crop)
        return {
            "images": torch.stack(crops),             # (N, 3, 64, 32)
            "labels": torch.tensor([int(ch) for ch in reading], dtype=torch.long),
            "id": record["id"],
            "reading": reading,                       # preserves leading zeros
            "digit_count": n,
            "half_word": int(record["half_word"]),
            "carry_digits": int(record["carry_digits"]),
        }


def collate_registers(batch):
    """Pad every register to the longest register in this batch.

    mask True = real digit, False = padding. Labels at padding = -100.
    """
    B = len(batch)
    if B == 0:
        raise ValueError("Empty batch")
    max_n = max(s["digit_count"] for s in batch)
    c, h, w = batch[0]["images"].shape[1:]
    images = torch.zeros((B, max_n, c, h, w), dtype=batch[0]["images"].dtype)
    labels = torch.full((B, max_n), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    for i, sample in enumerate(batch):
        n = sample["digit_count"]
        images[i, :n] = sample["images"]
        labels[i, :n] = sample["labels"]
        mask[i, :n] = True
    return {
        "images": images,                           # (B, max_N, 3, 64, 32)
        "labels": labels,                           # (B, max_N), ignore_index=-100
        "mask": mask,                               # (B, max_N), True for real digits
        "ids": [s["id"] for s in batch],
        "readings": [s["reading"] for s in batch],
        "digit_counts": torch.tensor([s["digit_count"] for s in batch]),
        "half_word": torch.tensor([s["half_word"] for s in batch]),
        "carry_digits": torch.tensor([s["carry_digits"] for s in batch]),
    }


def make_loaders(root, batch_size=32, num_workers=0, *, seed=42, pin_memory=None):
    datasets = {split: WaterMeterDataset(root, split) for split in ("train", "val", "test")}
    seen = set()
    for split, dataset in datasets.items():
        if seen.intersection(dataset.ids):
            raise ValueError(f"Register IDs repeat across splits in {split}")
        seen.update(dataset.ids)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_registers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            generator=torch.Generator().manual_seed(seed),
        )
        for split, dataset in datasets.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="Extracted stage_recognition_shared_dataset folder")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    loaders = make_loaders(args.root, batch_size=args.batch_size)
    for name, loader in loaders.items():
        batch = next(iter(loader))
        print(f"{name}: {len(loader.dataset)} registers, images={tuple(batch['images'].shape)}, "
              f"labels={tuple(batch['labels'].shape)}, mask={tuple(batch['mask'].shape)}")
        print("  first readings:", batch["readings"][:3])
        assert (batch["labels"][~batch["mask"]] == -100).all()
        assert (batch["labels"][batch["mask"]] >= 0).all()
    print("DataLoader smoke test PASSED")


if __name__ == "__main__":
    main()
