# Single-Digit Localization Training and Evaluation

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

## Inference

To run inference on an image after installing the Python dependencies in `requirements.txt`:

```bash
python inference.py --weights ../../single_digit_BB_model_weight/best.pt \
  --source /path/to/image.png --output runs/predictions --device cpu
```

The script saves a visualization and JSON containing the predicted four-corner keypoints in TL, BL, BR, TR order. Set `--device` to an available GPU when appropriate. Input filenames should have distinct stems to avoid overwriting results.

## Digit-window geometry filter

`geometry_filter.py` provides `filter_digit_windows(detections)` for the
Phase II-to-III integration. Apply it after YOLO Pose inference and before
sorting and rectifying digit windows. Each detection contains `score`,
`box` as `[xmin, ymin, xmax, ymax]`, and `quad` as four points in
TL, BL, BR, TR order, all in register-image pixels. It returns original
indices to keep and a dictionary of rejected indices and reasons. The reproduction pipeline `inference.py` calls the filter automatically.
Other integration workers must call it themselves; it does not load models
or perform recognition.

Settings: confidence >= 0.25; minimum width 65% of the same image's median
predicted box width. The original conservative rules also check validity,
minimum size and aspect ratio at 30% of their medians, vertical displacement
at 0.85 median heights, and near-duplicate boxes at IoU > 0.75. No digit count
is forced. Fewer than three proposals skip the median geometry rules.

The 65% width threshold was chosen after inspecting seven samples in the
111-image end-to-end evaluation set. It is exploratory and was not selected
on an independent validation set. It can remove real narrow or distorted
windows. The earlier 91/111 result at confidence 0.70 on that set, after four label corrections,
is not an unbiased estimate of generalization.
