"""JSON serialization and streaming file checksums."""

import hashlib
import json
from pathlib import Path
from typing import Any, Union

PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    """Hash a file without loading a dataset archive into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: PathLike) -> Any:
    """Read an existing JSON document."""
    return json.loads(Path(path).read_text())


def write_json(path: PathLike, value: Any, *, sort_keys: bool = True) -> None:
    """Keep the pipeline's original indented, sorted JSON artifact format."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, indent=2, sort_keys=sort_keys) + "\n")

