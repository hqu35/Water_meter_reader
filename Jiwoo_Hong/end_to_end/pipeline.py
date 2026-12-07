"""Compose the two Task C workers without owning their inference."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_A = "Manus_Kumer.register_worker"


@dataclass(frozen=True)
class Checkpoints:
    detection: Path = ROOT / "Ryan_Qu/Phase_detection/Detection_Model_Weight/best.pt"
    orientation: Path = ROOT / "Ryan_Qu/Phase_orientation_classifier/Orientation_Weight/best.pt"
    localization: Path = ROOT / "Ryan_Qu/Phase_single_digit_BB/single_digit_BB_model_weight/best.pt"
    recognition: Path = ROOT / "Jiwoo_Hong/Phase_reading_from_single_BB/integration/best_model.pt"


@dataclass
class Prediction:
    reading: str | None = None
    failure_stage: str | None = None
    error: str | None = None
    debug: dict | None = None


def _rgb_uint8(image):
    return (isinstance(image, np.ndarray) and image.dtype == np.uint8
            and image.ndim == 3 and image.shape[2] == 3 and image.size > 0)


def _last_debug(worker):
    try:
        getter = getattr(worker, "get_last_debug", None)
        if getter is None:
            return {}
        data = getter()
        if data is None:
            return {}
        if not isinstance(data, Mapping):
            raise TypeError("get_last_debug() must return a mapping or None")
        return dict(data)
    except Exception as exc:
        return {"debug_error": f"{type(exc).__name__}: {exc}"}


class Pipeline:
    def __init__(self, register_worker, reading_worker):
        self.register_worker = register_worker
        self.reading_worker = reading_worker

    def predict(self, original_rgb_uint8, *, debug=False):
        trace = {} if debug else None
        if not _rgb_uint8(original_rgb_uint8):
            return Prediction(failure_stage="input", error="Expected nonempty H×W×3 RGB uint8",
                              debug=trace)
        try:
            upright = self.register_worker.predict(original_rgb_uint8)
        except Exception as exc:
            return Prediction(failure_stage="worker_a", error=f"{type(exc).__name__}: {exc}",
                              debug=trace)
        if trace is not None:
            trace["worker_a"] = _last_debug(self.register_worker)
        if upright is None or not _rgb_uint8(upright):
            message = "No upright register" if upright is None else "Invalid RGB uint8 register crop"
            return Prediction(failure_stage="worker_a", error=message, debug=trace)
        if trace is not None:
            trace["upright_register_rgb"] = upright

        try:
            reading = self.reading_worker.predict(upright)
        except Exception as exc:
            return Prediction(failure_stage="worker_b", error=f"{type(exc).__name__}: {exc}",
                              debug=trace)
        if trace is not None:
            trace["worker_b"] = _last_debug(self.reading_worker)
        if not isinstance(reading, str) or not reading.strip():
            message = "No reading" if reading is None else "Expected a nonempty reading string"
            return Prediction(failure_stage="worker_b", error=message, debug=trace)
        return Prediction(reading=reading, debug=trace)


def _worker_class(module, name):
    try:
        return getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"Cannot import {module}.{name}: {exc}") from exc


def load_pipeline(worker_b_module, *, worker_a_module=DEFAULT_WORKER_A,
                  checkpoints=Checkpoints(), device="cpu"):
    """Load each worker once. Module names are dotted imports from the checkout."""
    if not worker_b_module:
        raise ValueError("Set the confirmed Worker B module before loading the real pipeline")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    register_class = _worker_class(worker_a_module, "RegisterWorker")
    reading_class = _worker_class(worker_b_module, "ReadingWorker")
    for path in (checkpoints.detection, checkpoints.orientation,
                 checkpoints.localization, checkpoints.recognition):
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
    return Pipeline(
        register_class(checkpoints.detection, checkpoints.orientation, device),
        reading_class(checkpoints.localization, checkpoints.recognition, device),
    )
