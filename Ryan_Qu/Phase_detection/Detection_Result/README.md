# Stage I OBB Experiment Results

This report presents the `notebook_run_new` reproduction of the YOLO11n-OBB register detector. The frozen Dryad selection contains 2,400 training, 400 validation, and 800 held-out test images. Training used 30 epochs on a Tesla T4, image size 640, batch size 32, AdamW, learning rate 0.001, and seed 20261022. The best checkpoint was selected using validation OBB fitness.

| Held-out test metric | Value |
| --- | ---: |
| Precision | 99.875% |
| Recall | 99.479% |
| mAP@0.50 | 99.495% |
| mAP@0.50–0.95 | 85.456% |

Ultralytics 8.4.0 evaluates OBB localization using probabilistic rotated IoU. These metrics do not measure orientation classification or digit recognition.

## Training and evaluation plots

The training plot includes training losses and validation metrics across epochs.
The confusion matrix summarizes the held-out test detections.

![Stage I training loss and validation curves](Training_Result/stage1_obb_results.png)

![Stage I held-out test confusion matrix](Evaluation_Result/confusion_matrix.png)

- `Training_Result/stage1_obb_results.png`: training loss and validation curves.
- `Model_Weight/best.pt`: validation-selected model checkpoint for inference.
- `Evaluation_Result/final_metrics.json`: selected-checkpoint validation and held-out test metrics.
- `Evaluation_Result/`: confusion matrices and precision, recall, F1, and precision–recall curves from the held-out test set.
- The new checkpoint, per-epoch CSV and other artifacts are stored locally in `../outputs/stage1_obb/notebook_run_new/artifacts/`, which is ignored by Git.
- The original experiment and a backup of its previously published plot and metrics remain under `../outputs/stage1_obb/final_run/artifacts/`.

See [the Stage I guide](Detection_Experiment_Guide.md) for data and reproduction details.
