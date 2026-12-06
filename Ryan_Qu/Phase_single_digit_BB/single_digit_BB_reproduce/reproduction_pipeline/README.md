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

## Input data

Data are not included. Obtain the same archives from `watermeter-agent/stage_II_single_digit_training`, place them in `archives/`, and rename them:

- `YOLO_Pose_detection_training_set_manual_label.zip` → `archives/real.zip`
- `diffusion_pose_dataset.zip` → `archives/diffusion.zip`
- the converted `graphics_pose.zip` → `archives/graphics.zip`

All three archives are required. The graphics archive must already contain YOLO-Pose labels in `graphics_pose_dataset/labels/train/` alongside images in `graphics_pose_dataset/images/train/`. The prepared `graphics_pose.zip` is distributed separately; rename it to `archives/graphics.zip`. The preparer preserves the real split and copies the existing labels without transforming them.

## CHTC: one job per experiment

From this directory, update `container_image` in `chtc/train.sub` to a compatible Apptainer image accessible to your account. The recorded image URI belongs to the original account and is an example; it is not included. It contains Python, PyTorch 2.11 and CUDA 12.8. The worker installs the original pinned Python packages into execution-node scratch and requires network access to the package index. Check your own CHTC access, staging quota, runtime and applicable resource policies before submitting.

```bash
mkdir -p archives logs outputs
# Place the three renamed archives in archives/ first.
condor_submit chtc/train.sub experiment=E1
condor_submit chtc/train.sub experiment=E2
condor_submit chtc/train.sub experiment=E3
condor_submit chtc/train.sub experiment=E4
condor_q
```

Each independent single-GPU job prepares its selected dataset on worker-local scratch, trains from the base model, then calls the separate `evaluate.py` on the test split. A normally completed job returns `outputs/E3.<cluster>.0/` (and similarly for other experiments), including `dataset_counts.json`, `training/weights/best.pt`, `training/weights/last.pt`, training metrics, and `test/test_metrics.json`. Streamed Condor logs are in `logs/`. Worker failures may leave only partial outputs; this simplified example has no periodic off-node checkpoints or resume mechanism, so an interrupted job must be restarted.

## CHTC data location and staging

Run `condor_submit` from this `reproduction_pipeline` directory. For small input archives, place the three renamed ZIP files in `archives/` as shown above. HTCondor transfers each listed file to the execution node scratch directory; the worker reads the transferred archive filenames from scratch. The worker creates the prepared dataset there, and the generated YAML points to that job's scratch directory. Results are transferred to the submit-side `outputs/` directory after the job exits.

For large archives, follow the [CHTC file-transfer guide](https://chtc.cs.wisc.edu/uw-research-computing/htc-job-file-transfer/) to place files in your own staging directory and replace the corresponding entries in `transfer_input_files` in `chtc/train.sub` with your account-specific `osdf:///` or `file:///` URI. Keep the destination basenames `real.zip`, `diffusion.zip`, and `graphics.zip`: the worker expects those names in scratch. Select the transfer method based on archive size and current CHTC policy. Configure a container image accessible to your account as described above.

## Local Mac or Linux

Use Python 3.10–3.12 and create a virtual environment. These scripts default to CPU; on a compatible Apple Silicon installation, `--device mps` may work. macOS execution has not been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare_dataset.py --experiment E3 --archives archives --output prepared_E3
python train.py --data prepared_E3/dataset/dataset.yaml --output runs --name E3 --device cpu
python evaluate.py --data prepared_E3/dataset/dataset.yaml --weights runs/E3/weights/best.pt --split test --output runs --name E3_test --device cpu
python inference.py --weights runs/E3/weights/best.pt --source /path/to/image_or_folder --output runs/predictions --device cpu
```

Training performs normal per-epoch validation, while test evaluation is a separate entry point. Inference saves annotated images and JSON pixel coordinates, connecting the four corners. Give input images distinct filename stems to prevent overwrites. The prepared YAML contains an absolute data path; rerun preparation or update its `path` if the data folder moves. Output directories should not already contain a run with the same name.
