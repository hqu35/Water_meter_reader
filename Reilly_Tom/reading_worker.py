"""Task B: Digit localization (YOLO-Pose) + recognition (ResNet-18 + Transformer).

Default YOLO-Pose detection settings:
  - conf: 0.25 (confidence threshold)
  - iou: 0.45 (NMS IoU threshold)

The current Stage III checkpoint predicts 10 digit classes (0-9), not the
proposed 20 rolling-state classes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

TARGET_WIDTH = 32
TARGET_HEIGHT = 64
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "Ryan_Qu").is_dir() and (candidate / "Jiwoo_Hong").is_dir():
            return candidate
    if len(start.parents) >= 2:
        return start.parents[1]
    return start.parent


def _load_module_from_path(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Required module not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        print("[ReadingWorker] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return target


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
STAGE3_DIR = REPO_ROOT / "Jiwoo_Hong" / "Phase_reading_from_single_BB"
STAGE3_INTEGRATION_DIR = STAGE3_DIR / "integration"
PREPARE_PY = REPO_ROOT / "Ryan_Qu" / "Phase_reading_from_single_BB" / "keyboard_digit_annotation" / "prepare.py"
FILTER_PY = REPO_ROOT / "Ryan_Qu" / "Phase_single_digit_BB" / "single_digit_BB_reproduce" / "reproduction_pipeline" / "geometry_filter.py"

DEFAULT_LOCALIZATION_WEIGHTS = (
    REPO_ROOT / "Ryan_Qu" / "Phase_single_digit_BB" / "single_digit_BB_model_weight" / "best.pt"
)
DEFAULT_RECOGNITION_WEIGHTS = STAGE3_INTEGRATION_DIR / "best_model.pt"

if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))

_prepare_mod = _load_module_from_path("task_b_prepare", PREPARE_PY)
rectify = _prepare_mod.rectify
filter_digit_windows = _load_module_from_path("task_b_geometry_filter", FILTER_PY).filter_digit_windows

_infer_mod = _load_module_from_path("task_b_infer", STAGE3_INTEGRATION_DIR / "infer.py")
_dataset_mod = _load_module_from_path("task_b_stage3_dataset", STAGE3_DIR / "water_meter_stage3_dataset.py")
IMAGE_TRANSFORM = _dataset_mod.IMAGE_TRANSFORM


def fit_crop_to_64x32(crop_bgr: np.ndarray) -> Image.Image:
    """Resize crop preserving aspect ratio and center on a black 64x32 (HxW) canvas.
    Returns a PIL RGB Image sized (32, 64) for Stage III recognition.
    """
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel crop, got shape {crop_bgr.shape}")
    h, w = crop_bgr.shape[:2]
    if h < 1 or w < 1:
        raise ValueError(f"Invalid crop dimensions: {(h, w)}")

    scale = min(TARGET_WIDTH / float(w), TARGET_HEIGHT / float(h))
    new_w = max(1, min(TARGET_WIDTH, int(round(w * scale))))
    new_h = max(1, min(TARGET_HEIGHT, int(round(h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(crop_bgr, (new_w, new_h), interpolation=interp)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    resized_pil = Image.fromarray(resized_rgb, mode="RGB")

    canvas = Image.new("RGB", (TARGET_WIDTH, TARGET_HEIGHT), (0, 0, 0))
    paste_x = (TARGET_WIDTH - new_w) // 2
    paste_y = (TARGET_HEIGHT - new_h) // 2
    canvas.paste(resized_pil, (paste_x, paste_y))
    return canvas


def _extract_quadrilaterals_from_result(result: Any, image_shape: tuple[int, int], keep: list[int]) -> list[np.ndarray]:
    """Extract TL, BL, BR, TR 4-point quadrilaterals and sort left-to-right by mean X."""
    if result.keypoints is None or result.keypoints.xy is None:
        return []

    kpts_xy = result.keypoints.xy
    if hasattr(kpts_xy, "cpu"):
        kpts_xy = kpts_xy.cpu().numpy()
    kpts_xy = np.asarray(kpts_xy, dtype=np.float32)

    if kpts_xy.ndim != 3 or kpts_xy.shape[0] == 0:
        return []
    if kpts_xy.shape[1] < 4:
        raise ValueError(f"Expected at least 4 keypoints per detection (TL, BL, BR, TR), got {kpts_xy.shape[1]}")

    h_img, w_img = image_shape[:2]
    detections: list[tuple[float, np.ndarray]] = []

    for index in keep:
        quad = kpts_xy[index, :4, :2].copy()
        if not np.isfinite(quad).all():
            continue
        quad[:, 0] = np.clip(quad[:, 0], 0.0, max(0.0, float(w_img - 1)))
        quad[:, 1] = np.clip(quad[:, 1], 0.0, max(0.0, float(h_img - 1)))
        center_x = float(np.mean(quad[:, 0]))
        detections.append((center_x, quad))

    detections.sort(key=lambda item: item[0])
    return [quad for _, quad in detections]


class ReadingWorker:
    """Connects Ultralytics YOLO-Pose digit localization to Stage III recognition.
    Default thresholds:
      - conf=0.25: minimum detection confidence score.
      - iou=0.45: Non-Maximum Suppression (NMS) intersection-over-union threshold.
    """

    def __init__(
        self,
        localization_weights: str | Path = DEFAULT_LOCALIZATION_WEIGHTS,
        recognition_weights: str | Path = DEFAULT_RECOGNITION_WEIGHTS,
        device: str | torch.device | None = None,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        imgsz: int | tuple[int, int] | None = None,
    ):
        self.device = _resolve_device(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = imgsz

        self.localization_weights = Path(localization_weights)
        self.recognition_weights = Path(recognition_weights)

        # Load both models once
        self.detector = YOLO(str(self.localization_weights))
        state = torch.load(self.recognition_weights, map_location="cpu", weights_only=True)
        model_mod = _load_module_from_path("task_b_stage3_model", STAGE3_DIR / "water_meter_stage3_model.py")
        self.recognizer = model_mod.WaterMeterRecognizer(pretrained=False)
        self.recognizer.load_state_dict(state["model"], strict=True)
        self.recognizer.to(self.device)
        self.recognizer.eval()

    def _recognize_crops(self, crops: list[Image.Image]) -> str:
        """Run Stage III recognizer on 5 or 6 PIL (32, 64) RGB images on self.device."""
        if len(crops) not in (5, 6):
            raise ValueError(f"Expected 5 or 6 crops, got {len(crops)}")
        if any(img.size != (TARGET_WIDTH, TARGET_HEIGHT) for img in crops):
            raise ValueError(f"Expected crops of size {(TARGET_WIDTH, TARGET_HEIGHT)}, got {[i.size for i in crops]}")

        tensors = [IMAGE_TRANSFORM(img.convert("RGB")) for img in crops]
        batch = torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.recognizer(batch)
            digits = logits.argmax(dim=-1)[0].tolist()
        return "".join(str(d) for d in digits)

    def predict(self, register_image: np.ndarray) -> str | None:
        """Predict register reading string from an upright RGB uint8 (H, W, 3) array.
        Returns None if the detected digit count is not 5 or 6.
        """
        if not isinstance(register_image, np.ndarray):
            raise TypeError(f"Expected NumPy ndarray, got {type(register_image).__name__}")
        if register_image.ndim != 3 or register_image.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) image, got shape {register_image.shape}")
        if register_image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got dtype {register_image.dtype}")

        # Convert RGB input -> BGR for Ultralytics inference and OpenCV rectify().
        register_bgr = cv2.cvtColor(register_image, cv2.COLOR_RGB2BGR)

        predict_kwargs: dict[str, Any] = {
            "source": register_bgr,
            "conf": self.conf,
            "iou": self.iou,
            "verbose": False,
            "device": str(self.device),
        }
        if self.imgsz is not None:
            predict_kwargs["imgsz"] = self.imgsz

        results = self.detector.predict(**predict_kwargs)
        if not results:
            print("[ReadingWorker] Detected 0 digits (expected 5 or 6); returning None.")
            return None

        result = results[0]
        if result.boxes is None or result.keypoints is None:
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        points = result.keypoints.xy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        proposals = [
            {"box": box.tolist(), "quad": quad.tolist(), "score": float(score)}
            for box, quad, score in zip(boxes, points, scores)
        ]
        keep, _ = filter_digit_windows(proposals)
        quads = _extract_quadrilaterals_from_result(result, register_bgr.shape, keep)
        digit_count = len(quads)
        if digit_count not in (5, 6):
            print(f"[ReadingWorker] Detected {digit_count} digits (expected 5 or 6); returning None.")
            return None

        padded_crops: list[Image.Image] = []
        for quad in quads:
            rectified_bgr = rectify(register_bgr, quad.tolist())
            padded_crops.append(fit_crop_to_64x32(rectified_bgr))

        return self._recognize_crops(padded_crops)


def run_tests(loc_weights: Path, rec_weights: Path, device: str) -> None:
    """Run invalid-count and end-to-end success checks."""
    worker = ReadingWorker(
        localization_weights=loc_weights,
        recognition_weights=rec_weights,
        device=device,
    )

    # 1. Invalid-count test: 0 detections -> None
    blank_rgb = np.zeros((128, 256, 3), dtype=np.uint8)
    invalid_result = worker.predict(blank_rgb)
    assert invalid_result is None, f"Expected None for blank image, got {invalid_result!r}"
    print("PASS invalid-count test (0 detections -> None)")

    # Exercise the bundled samples without requiring local shared datasets.
    sample_dir = Path(__file__).with_name("test_images")
    samples = sorted(sample_dir.glob("*.png"))
    if not samples:
        raise FileNotFoundError(f"No test images found in {sample_dir}")
    for sample in samples:
        bgr = cv2.imread(str(sample))
        if bgr is None:
            raise ValueError(f"Cannot read {sample}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prediction = worker.predict(rgb)
        assert prediction is None or (
            isinstance(prediction, str)
            and len(prediction) in (5, 6)
            and prediction.isdigit()
        ), f"Unexpected prediction: {prediction!r}"
        print(f"{sample.name}: {prediction if prediction is not None else 'no reading'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loc-weights", type=Path, default=DEFAULT_LOCALIZATION_WEIGHTS)
    parser.add_argument("--rec-weights", type=Path, default=DEFAULT_RECOGNITION_WEIGHTS)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO-Pose confidence threshold")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="YOLO-Pose NMS IoU threshold")
    parser.add_argument("--test", action="store_true", help="Run invalid-count and end-to-end predict() tests")
    args = parser.parse_args()

    if args.test:
        run_tests(args.loc_weights, args.rec_weights, args.device)
        return

    worker = ReadingWorker(
        localization_weights=args.loc_weights,
        recognition_weights=args.rec_weights,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
    )
    print(f"Initialized ReadingWorker on device={worker.device} (conf={worker.conf}, iou={worker.iou})")


if __name__ == "__main__":
    main()
