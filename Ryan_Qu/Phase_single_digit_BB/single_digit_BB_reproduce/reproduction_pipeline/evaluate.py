#!/usr/bin/env python3
"""Evaluate a trained model on a chosen dataset split."""
import argparse, json
from pathlib import Path
from ultralytics import YOLO

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True, help='Prepared dataset.yaml')
p.add_argument('--weights', required=True)
p.add_argument('--split', choices=['test','val'], default='test')
p.add_argument('--output', default='runs')
p.add_argument('--name', default='evaluation')
p.add_argument('--device', default='cpu')
p.add_argument('--workers', type=int, default=4)
a = p.parse_args()
result = YOLO(a.weights).val(data=str(Path(a.data).resolve()), split=a.split,
    imgsz=640, batch=16, device=a.device, workers=a.workers,
    project=a.output, name=a.name, exist_ok=False)
metrics = {k: float(v) for k, v in result.results_dict.items()}
path = Path(result.save_dir)/'test_metrics.json'
path.write_text(json.dumps(metrics, indent=2)+'\n')
print(json.dumps(metrics, indent=2))
print('Metrics saved:', path)
