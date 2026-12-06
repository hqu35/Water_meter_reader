#!/usr/bin/env python3
"""Download and extract the shared training dataset on the submit machine."""

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

DATASET_URL = "https://drive.google.com/file/d/19nvuLU9oiKz2POp5sYEOa5aF2TKWsF74/view?usp=drive_link"
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "data/Training_dataset.zip")
    args = parser.parse_args()
    archive = args.archive.expanduser().absolute()
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".download")
        subprocess.run(
            [sys.executable, "-m", "gdown", "--no-cookies", "--fuzzy", DATASET_URL, "-O", str(temporary)],
            check=True,
        )
        with ZipFile(temporary) as zipped:
            if not any(name.startswith("Training_dataset/") for name in zipped.namelist()):
                raise ValueError("ZIP does not contain Training_dataset/")
        temporary.replace(archive)
    dataset = archive.parent / "Training_dataset"
    if dataset.exists():
        print(f"Using existing dataset: {dataset}")
        return
    with ZipFile(archive) as zipped:
        members = [info for info in zipped.infolist() if info.filename.startswith("Training_dataset/")]
        if not members:
            raise ValueError("ZIP does not contain Training_dataset/")
        for info in members:
            if ".." in Path(info.filename).parts:
                raise ValueError(f"Invalid ZIP path: {info.filename}")
        zipped.extractall(archive.parent, members=members)
    print(f"Archive: {archive}\nDataset: {dataset}")


if __name__ == "__main__":
    main()
