# EXP18: single-digit pose ablation reproducibility pipeline

This is a simplified, fresh-run implementation of the EXP18 pipeline. E1–E4 share the same scripts; only the chosen training sources differ:

| Experiment | Real train | Diffusion | Graphics |
|---|---:|---:|---:|
| E1 | 524 | 2,177 | 0 |
| E2 | 524 | 0 | 300 |
| E3 | 524 | 2,177 | 300 |
| E4 | 0 | 2,177 | 300 |

All experiments use the original 40 real validation images and 100 real test images. Digit slots are one class, represented by an axis-aligned detection box plus four keypoints in TL, BL, BR, TR order. The model is `yolo26n-pose.pt`. Settings: at most 45 epochs, batch 16, image size 640, seed 42, patience 20, and both flips disabled. Ultralytics' default pose loss and remaining hyperparameters are used. E4 originally stopped at epoch 28 because patience was exhausted; an epoch limit is not a guarantee of 45 completed epochs.

This reproduces the design at a high level; it is not an exact replay. In particular, the published E1 resumed at epoch 11 after initially training under a 100-epoch schedule, whereas this pipeline starts with a 45-epoch schedule. Differences in hardware, software and randomness can also change results. The real validation/test images were used in LoRA training and some synthetic generation references, so test scores are exploratory and not an independent generalization estimate.

## Download the training data

Download link: [Training_dataset.zip on Google Drive](https://drive.google.com/file/d/19nvuLU9oiKz2POp5sYEOa5aF2TKWsF74/view?usp=drive_link). The link must be accessible to the person downloading it.

Run these commands once from this `reproduction_pipeline` directory on the CHTC submit machine:

```bash
python3 -m pip install --user gdown
python3 download_dataset.py
mkdir -p logs outputs
```

The download script saves `data/Training_dataset.zip` and extracts `data/Training_dataset/`, containing `YOLO_Pose_detection_training_set_manual_label/`, `diffusion_pose_dataset/`, and `graphics_pose_dataset/`. Existing files are reused. These data and generated results are ignored by Git. The real split is preserved; the script does not relabel images.

## CHTC: one job per experiment

Update `container_image` in `chtc/train.sub` to a compatible Apptainer image accessible to your account. The included URI belongs to the original account. The worker installs pinned packages into execution-node scratch and needs package-index network access.

```bash
condor_submit chtc/train.sub experiment=E1
condor_submit chtc/train.sub experiment=E2
condor_submit chtc/train.sub experiment=E3
condor_submit chtc/train.sub experiment=E4
condor_q
```

HTCondor transfers `data/Training_dataset.zip` and the scripts to each execution node. The worker extracts the ZIP into job-local scratch, combines the appropriate sources, trains, and evaluates the best checkpoint on the fixed test split. A completed job returns `outputs/E3.<cluster>.0/` and streamed logs appear in `logs/`. This simplified workflow does not implement off-node periodic checkpointing or resume.

## CHTC data location and staging

The locally inspected upload archive is about 872 MiB. [CHTC's file-transfer guide](https://chtc.cs.wisc.edu/uw-research-computing/htc-job-file-transfer/) recommends `/home` for files below 1 GB, subject to quota and current policy, so the default submit file uses `data/Training_dataset.zip`. If the actual downloaded file is larger or policy requires staging, place the archive in your own `/staging` area and replace the `data/Training_dataset.zip` entry in `chtc/train.sub` with your account-specific `osdf:///` or `file:///` URI. Keep its basename `Training_dataset.zip`; the worker reads that name in scratch. Do not assume the submit machine's local paths exist on the execution node.

## Local Mac or Linux

Use Python 3.10–3.12 and create a virtual environment. These scripts default to CPU; on a compatible Apple Silicon installation, `--device mps` may work. macOS execution has not been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt gdown
python download_dataset.py
python prepare_dataset.py --experiment E3 --dataset-root data/Training_dataset --output prepared_E3
python train.py --data prepared_E3/dataset/dataset.yaml --output runs --name E3 --device cpu
python evaluate.py --data prepared_E3/dataset/dataset.yaml --weights runs/E3/weights/best.pt --split test --output runs --name E3_test --device cpu
python inference.py --weights runs/E3/weights/best.pt --source /path/to/image_or_folder --output runs/predictions --device cpu
```

Training performs normal per-epoch validation, while test evaluation is a separate entry point. Inference saves annotated images and JSON pixel coordinates, connecting the four corners. Give input images distinct filename stems to prevent overwrites. The prepared YAML contains an absolute data path; rerun preparation or update its `path` if the data folder moves. Output directories should not already contain a run with the same name.
