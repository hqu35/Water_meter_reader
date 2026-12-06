#!/usr/bin/env bash
set -euo pipefail
cd "${_CONDOR_SCRATCH_DIR:?}"
experiment="${1:?Pass E1, E2, E3 or E4}"
mkdir -p results packages settings tmp
export TMPDIR="$PWD/tmp" YOLO_CONFIG_DIR="$PWD/settings" MPLCONFIGDIR="$PWD/settings" PYTHONPATH="$PWD/packages" PYTHONUNBUFFERED=1
python -m pip install --no-cache-dir --target "$PWD/packages" --no-deps 'ultralytics==8.4.216' 'opencv-python-headless==5.1.0.95' 'matplotlib==3.11.2' 'pandas==3.1.1' 'polars==2.1.0' 'polars-runtime-32==2.1.0' 'ultralytics-thop==2.2.5' 'contourpy==1.4.0' 'cycler==0.12.1' 'fonttools==4.68.0' 'kiwisolver==1.5.1' 'pyparsing==3.3.3' 'python-dateutil==4.0.0' 'six==1.17.0'
python -m zipfile -e Training_dataset.zip .
python prepare_dataset.py --experiment "$experiment" --dataset-root Training_dataset --output prepared
cp prepared/results/dataset_counts.json results/dataset_counts.json
python train.py --data prepared/dataset/dataset.yaml --model yolo26n-pose.pt --output results --name training --device 0
python evaluate.py --data prepared/dataset/dataset.yaml --weights results/training/weights/best.pt --split test --output results --name test --device 0
