#!/usr/bin/env python3
"""Train the EXP18 four-corner pose model; testing is a separate command."""
import argparse
from pathlib import Path
from ultralytics import YOLO

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True, help='Prepared dataset.yaml')
p.add_argument('--model', default=str(Path(__file__).parent/'weights/yolo26n-pose.pt'))
p.add_argument('--output', default='runs', help='Output project directory')
p.add_argument('--name', default='training')
p.add_argument('--device', default='cpu', help='cpu, mps (if supported), or CUDA GPU index')
p.add_argument('--workers', type=int, default=4)
a = p.parse_args()
YOLO(a.model).train(data=str(Path(a.data).resolve()), epochs=45, imgsz=640, batch=16,
    patience=20, seed=42, device=a.device, fliplr=0.0, flipud=0.0,
    workers=a.workers, save_period=10, project=a.output, name=a.name, exist_ok=False)
