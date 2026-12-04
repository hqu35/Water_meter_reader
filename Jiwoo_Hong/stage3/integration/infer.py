"""Load the saved Stage III checkpoint and read one ordered register."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

import torch
from PIL import Image

STAGE3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE3))
from water_meter_stage3_dataset import IMAGE_TRANSFORM
from water_meter_stage3_model import WaterMeterRecognizer

CHECKPOINT = Path(__file__).with_name("best_model.pt")


def load_model(checkpoint: Path = CHECKPOINT) -> WaterMeterRecognizer:
    # Complete weights are in the checkpoint, so no ImageNet download is needed.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = WaterMeterRecognizer(pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


@torch.inference_mode()
def recognize(model: WaterMeterRecognizer, crops: Sequence[Image.Image]) -> dict:
    """Read upright digit crops supplied in left-to-right register order."""
    if len(crops) not in (5, 6):
        raise ValueError("Expected five or six digit crops")
    if any(image.size != (32, 64) for image in crops):
        raise ValueError("Each digit crop must be 32 pixels wide and 64 pixels high")
    images = torch.stack([IMAGE_TRANSFORM(image.convert("RGB")) for image in crops]).unsqueeze(0)
    logits = model(images)
    digits = logits.argmax(dim=-1)[0].tolist()
    return {"reading": "".join(str(digit) for digit in digits),
            "digits": digits, "logits_shape": list(logits.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True, help="Folder containing 0.png through 4.png or 5.png")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    names = {path.name for path in args.crops.glob("*.png")}
    if names not in ({f"{i}.png" for i in range(5)}, {f"{i}.png" for i in range(6)}):
        parser.error("--crops must contain exactly 0.png through 4.png or 5.png")
    crops = []
    for i in range(len(names)):
        with Image.open(args.crops / f"{i}.png") as image:
            crops.append(image.convert("RGB"))
    try:
        result = recognize(load_model(args.checkpoint), crops)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
