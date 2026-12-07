# Water Meter Reader

A CS539 computer vision project that reads mechanical water-meter registers
from photographs. The pipeline detects and rectifies the register, corrects
its orientation, locates individual digit windows, and recognizes the reading.

## Pipeline

1. **Register detection:** a YOLO11n-OBB model locates the register in the
   original meter photograph.
2. **Rectification and orientation:** register geometry produces a rectified
   register crop and a rectified full-meter image. A ViT-Small classifier
   predicts the full image's orientation; its result corrects the crop by 0°
   or 180°.
3. **Digit localization and rectification:** YOLO-Pose predicts four corners
   for each digit window in TL, BL, BR, TR order. Geometry filtering removes
   inconsistent detections, and the remaining windows are sorted left to right.
   For each quadrilateral, OpenCV computes a homography from its four predicted
   corners to the corners of a rectangle. A perspective warp then extracts a
   straightened digit crop, accounting for rotation and perspective distortion.
4. **Digit recognition:** each rectified crop is resized while preserving its
   aspect ratio, then centered on a black **64 × 32 pixel canvas** (height ×
   width). The ordered RGB crops receive the recognition model's normalization
   and are passed to a ResNet-18 and Transformer, which predicts each digit and
   returns the complete reading as a string, preserving leading zeros.

## Synthetic Data Generation — Phase II

These register images were generated using diffusion models for the Phase II
synthetic data experiment. Each image has four-corner digit-window annotations
for training the single-digit localization model. Generated digit appearances
and numerical identities are not necessarily reliable, so this dataset is not
intended for training the final digit recognition model.

![Diffusion-generated register images with digit-window quadrilateral annotations](assets/phase2_synthetic_data_demo.png)

## Integration workers

| Component | Location | Responsibility |
| --- | --- | --- |
| Register worker | [Manus_Kumer/register_worker.py](Manus_Kumer/register_worker.py) | Combines register detection, rectification, and orientation correction. |
| Reading worker | [Reilly_Tom/](Reilly_Tom/) | Assigned digit-localization and recognition integration. The `ReadingWorker` implementation is not yet present in this checkout. |
| End-to-end orchestration | [Jiwoo_Hong/end_to_end/](Jiwoo_Hong/end_to_end/) | Pipeline, evaluation code, and notebook that connect the two workers. The real pipeline requires an available `ReadingWorker`. |

The integration code is a framework for the complete pipeline; it should not
be presented as a finished end-to-end evaluation until both workers and the
chosen evaluation data are available. Component test metrics measure their
own tasks and are not equivalent to end-to-end reading accuracy.

## Models and experiments

| Phase | Implementation and reproduction | Results | Inference weight |
| --- | --- | --- | --- |
| Register detection | [Phase detection](Ryan_Qu/Phase_detection/README.md); [training and evaluation notebook](Ryan_Qu/Phase_detection/stage1_train_and_evaluate_colab.ipynb) | [Detection results](Ryan_Qu/Phase_detection/Detection_Result/README.md) | [best.pt](Ryan_Qu/Phase_detection/Detection_Model_Weight/best.pt) |
| Orientation classification | [Phase orientation classifier](Ryan_Qu/Phase_orientation_classifier/README.md); [Colab notebook](Ryan_Qu/Phase_orientation_classifier/orientation_train_and_evaluate_colab.ipynb) | [Classifier results](Ryan_Qu/Phase_orientation_classifier/Classifier_Experiment_Results/README.md) | [best.pt](Ryan_Qu/Phase_orientation_classifier/Orientation_Weight/best.pt) |
| Digit localization | [Phase single-digit BB](Ryan_Qu/Phase_single_digit_BB/README.md); [reproduction pipeline](Ryan_Qu/Phase_single_digit_BB/single_digit_BB_reproduce/reproduction_pipeline/README.md) | [E0–E4 ablation results](Ryan_Qu/Phase_single_digit_BB/Single_Digit_Bounding_Box_Result/README.md) | [E3 best.pt](Ryan_Qu/Phase_single_digit_BB/single_digit_BB_model_weight/best.pt) |
| Digit recognition | [Stage III](Jiwoo_Hong/stage3/README.md); [recognition inference](Jiwoo_Hong/stage3/integration/README.md) | [Recognition results](Jiwoo_Hong/stage3/Recognition_Results/README.md) | [best_model.pt](Jiwoo_Hong/stage3/integration/best_model.pt) |

Ryan's `*_reproduce` directories contain model preparation and reproduction
code. The `*_Result` and `*_Results` directories contain experiment reports,
metrics, and plots. The four inference weights linked above are tracked in
Git; other experiment checkpoints and full training outputs may be ignored
and available only locally. Phase II E0 was retrained in Colab; E1–E4 ran on
CHTC. Consult the linked reports for configurations and limitations.

The Phase II [geometry filter](Ryan_Qu/Phase_single_digit_BB/single_digit_BB_reproduce/reproduction_pipeline/README.md#digit-window-geometry-filter)
is included in its reproduction inference script. Its 0.25 confidence and
65%-of-median-width settings were explored on evaluation examples and need
independent validation; other integration workers must explicitly call it.

## Data and setup

Training datasets and generated outputs are generally not included in Git.
The phase-specific READMEs describe dataset downloads and runtime setup:
Phase I and orientation provide Colab notebooks, Phase II documents its CHTC
workflow and E0 Colab retraining, and Stage III provides a Colab notebook.
The local `Ryan_Qu/shared_dataset/` directory is ignored by Git.

The original water-meter data is available from
[Dryad](https://doi.org/10.5061/dryad.7d7wm3860). Check each experiment's
report for dataset selection and test-set limitations before comparing or
reporting results.
