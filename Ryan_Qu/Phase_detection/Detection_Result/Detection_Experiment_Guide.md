# Stage I: Register localization with YOLO-OBB

Stage I finds the digit register in a full mechanical water-meter photo. The
detector returns four oriented corners and a confidence score. OpenCV uses the
register's long axis to make it horizontal; the axis alone does not tell us
which way the digits face.

The intended pipeline is **detect the register → rotate the full frame with
OpenCV → classify its orientation with our locally trained ViT-Small → apply a
180° correction if needed → crop the register**. The team tested detection,
full-frame rectification, and local orientation classification together in a
[100-image pilot](../../Phase_orientation_classifier/README.md#separate-100-image-review).
The pilot saved predictions without applying the classifier's correction. The
detector's `predict` command is also standalone: it returns a rotation-aligned
crop, but does not resolve the 180° ambiguity. Single-digit detection and meter
reading are outside the scope of this detector.

## Data and labels

The frozen subset contains **2,400 train**, **400 validation**, and **800
held-out test** images from the Dryad Word-Wheel Water Meter Dataset. Training
and validation were selected from the official training pool; test used the
official test pool. The selection seed was `20261022`. No synthetic images
were used.

For each exact image/mask pair, OpenCV fits a minimum-area rectangle enclosing
the foreground pixels. Boundary cases are padded before normalization. Each
label is one class-0 register followed by four ordered, normalized corners:
`0 x1 y1 x2 y2 x3 y3 x4 y4`. The frozen source inventory and split manifest
record the identities used in the experiment.

Preparation checks the source splits, image/mask pairing and dimensions,
and OBB geometry as it converts the data. Historical annotation sheets may be available locally in
`register_BB_annotation_inspection/`; this directory is excluded from Git.

## Training and held-out results

The team fine-tuned `yolo11n-obb.pt` on a Colab **NVIDIA T4** with Ultralytics
**8.4.0** for **30 epochs**. The [configuration](../configs/stage1_obb.json)
records the settings: 640-pixel inputs, batch size 32, AdamW with initial
learning rate 0.001, three warmup epochs, and patience 10. AMP and the configured
augmentations were disabled. Validation OBB fitness selected `best.pt`; the
held-out test set did not select the checkpoint.

| Test images | Precision | Recall | OBB mAP@0.50 | OBB mAP@0.50–0.95 |
| ---: | ---: | ---: | ---: | ---: |
| 800 | 0.9987 | 0.9948 | 0.9949 | 0.8546 |

Ultralytics computes these AP metrics with probabilistic rotated IoU. The
saved exact polygon-IoU operating-point report is a separate diagnostic.
Neither measures orientation accuracy or digit-reading accuracy. See the
[training and validation curves](Training_Result/stage1_obb_results.png).

## Reproducibility and local artifacts

Run the commands below from `Ryan_Qu/Phase_detection/`. The reproduced detector
checkpoint is located at
`outputs/stage1_obb/notebook_run_new/artifacts/runs/register_yolo11n_obb/weights/best.pt`.
The same run's `artifacts/` directory holds the test metrics, logs, GPU and
environment details, and frozen dataset inventory. Back up the raw archive,
source inventory, split manifest, and checkpoint separately: they are not
included in a fresh Git clone.

**Prepare a fresh run.** From `Phase_detection/`, provide the original ZIP and
frozen selection. Use `--replace` only when regenerating a prepared dataset.

```bash
python -m pip install -r environment_setup/requirements-stage1-obb.txt
RUN=outputs/stage1_obb/reproduction
python -m register_detection_reproduce.convert_masks_to_yolo_obb --root "$RUN" \
  --archive ../shared_dataset/dryad_word_wheel/raw/Word-Wheel_Water_Meter_Dataset.zip \
  --selection Dataset_Manifest/stage1_original_selection.json
python -m register_detection_reproduce.train --root "$RUN"
python -m register_detection_reproduce.evaluate --root "$RUN" --weights /path/to/best.pt
```

Training and evaluation require a CUDA GPU. The Stage I Colab notebook
provides the preparation, training and evaluation workflow.
The exact polygon-IoU diagnostic above describes the historical experiment and
is not part of the current evaluation script.

**Detector-only inference:**

```bash
python -m register_detection_reproduce.inference --weights /path/to/best.pt --image /path/to/meter.jpg \
  --output outputs/stage1_obb/example
```

The detector predicts the OBB. To also generate a horizontal crop, run:

```bash
python -m register_rectification.run_pipeline --weights /path/to/best.pt \
  --image /path/to/meter.jpg --output outputs/stage1_obb/example_crop
```

A horizontal crop may still be upside down.
