# CS539 — Mechanical Water Meter Reading

The Stage I files are under `Ryan_Qu/Phase_detection/`. Run the commands in
this documentation from within that directory.
Existing archived experiment records may contain their original absolute paths.

Stage I detects the register with a YOLO11n-OBB model. `register_detection/`
contains conversion, training, evaluation, and detection. `register_rectification/`
turns an oriented detection into a horizontal register crop.
See the [Stage I guide](docs/STAGE1_OBB.md) for results and reproduction.

| Path | Purpose |
|---|---|
| `register_detection/` | Dataset conversion, detector training, evaluation and inference. |
| `register_rectification/` | Horizontal register cropping and the detection-to-crop pipeline. |
| `auxiliary/` | Shared OBB geometry. |
| `stage1_python_worker/obb/` | Existing configuration, full-image rotation and legacy Colab transport. |
| `Dataset_Manifest/` | Original Stage I image and mask selection. |
| `environment_setup/` | Python dependency files for Stage I and historical pilot environments. |
| `configs/stage1_obb.json` | Frozen Stage I configuration. |
| `dataset/stage_I_Register_OBB/` | Local 2,400 train / 400 validation / 800 test subset, labels and frozen split metadata. |
| `../shared_dataset/dryad_word_wheel/raw/` | Original Dryad ZIP. |
| `Stage_1_OBB_Experiment_Results/` | Git-visible training plot and final validation/test metrics. |
| `outputs/` | Local experiment outputs, checkpoint, human-review data and results. |
| `tests/` | Geometry, data integrity, workflow and integration tests. |
| `notes/` | Supplementary study notes. |

Raw data, checkpoints and human annotation files are kept locally and excluded
from Git. The historical OBB inspection sheets are tracked separately. See the [dataset description](dataset/README.md)
for what must be backed up; a fresh clone alone does not contain the exact data
or trained weights.

Stage II and Stage III are planned for digit localization and digit-state
recognition respectively. No digit-reading accuracy is claimed by Stage I.

Potential future data sources include [RITIKA Water Meter Digit Detection](https://universe.roboflow.com/ritika-1gfha/water-meter-jbktv-7vz5k-axdg-r8weg)
for digit localization and [SCUT Water Meter Number Dataset](https://github.com/HCIILAB/Water-Meter-Number-DataSet)
for digit-state recognition. A proposed 20-class scheme distinguishes ten stable
and ten transitional wheel states; extracting and aligning individual digit crops
from sequence labels remains a feasibility question.
