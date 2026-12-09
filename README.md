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
   aspect ratio, then centered and padded with black pixels to **64 × 32 pixels**
   (height × width). The ordered RGB crops receive the recognition model's normalization
   and are passed to a ResNet-18 and Transformer, which predicts each digit and
   returns the complete reading as a string, preserving leading zeros.

### System architecture

![Water-meter reading method overview](assets/water_meter_method_overview.svg)

The diagram shows five digit crops as an example; Worker B also supports
six-digit registers. The Transformer processes digit features; the ViT in
Phase I.5 is the image-based orientation classifier.

## Synthetic Data Generation — Phase II

These register images were generated with FLUX.3 for the Phase II synthetic
data experiment. Each image has four-corner digit-window annotations for
training the single-digit localization model. The generation workflow uses nine
random real reference images from the Dryad recognition dataset for appearance
and a graphics mask that distinguishes the central digit windows from the
surrounding structural features. Although the generated images generally
follow the prompt and mask, exact adherence to the intended geometry is not
guaranteed. We used these synthetic images in the Phase II digit-localization
ablation study, including E4, which combines diffusion-generated and
graphics-generated data without real training images.

![Schematic of the digit-window mask and surrounding structures](assets/digit_window_mask_explained.png)

![Diffusion-generated register images with digit-window quadrilateral annotations](assets/phase2_synthetic_data_demo.png)

The graphics dataset is designed to simulate **blurry and noisy samples**
for digit-window localization. It includes five lighting styles, with blur
and image degradation applied. The examples below show the original graphics
images alongside their four-corner digit-window annotations.

![Graphics-generated register images and digit-window annotations](assets/phase2_graphics_data_demo.png)

## Integration workers

| Component | Location | Responsibility |
| --- | --- | --- |
| Register worker | [Manus_Kumer/register_worker.py](Manus_Kumer/register_worker.py) | Combines register detection, rectification, and orientation correction. |
| Reading worker | [Reilly_Tom/reading_worker.py](Reilly_Tom/reading_worker.py) | Combines digit-window localization, rectification, and recognition. |
| End-to-end orchestration | [Jiwoo_Hong/end_to_end/](Jiwoo_Hong/end_to_end/) | Pipeline, evaluation code, and notebook connecting both workers. |

The two workers are connected and have been evaluated end to end. The
[final end-to-end notebook](final/end_to_end.ipynb) runs the
real workers for a single-image demonstration and displays saved results by
default. Set `RUN_FULL_EVALUATION = True` to rerun inference on all 210 images.
See [final/README.md](final/README.md) for setup and the required evaluation
archive. Component metrics are not end-to-end accuracy.

## Models and experiments

| Phase | Implementation and reproduction | Results | Inference weight |
| --- | --- | --- | --- |
| Register detection | [Phase detection](Ryan_Qu/Phase_detection/README.md); [training and evaluation notebook](Ryan_Qu/Phase_detection/stage1_train_and_evaluate_colab.ipynb) | [Detection results](Ryan_Qu/Phase_detection/Detection_Result/README.md) | [best.pt](Ryan_Qu/Phase_detection/Detection_Model_Weight/best.pt) |
| Orientation classification | [Phase orientation classifier](Ryan_Qu/Phase_orientation_classifier/README.md); [Colab notebook](Ryan_Qu/Phase_orientation_classifier/orientation_train_and_evaluate_colab.ipynb) | [Classifier results](Ryan_Qu/Phase_orientation_classifier/Classifier_Experiment_Results/README.md) | [best.pt](Ryan_Qu/Phase_orientation_classifier/Orientation_Weight/best.pt) |
| Digit localization | [Phase single-digit BB](Ryan_Qu/Phase_single_digit_BB/README.md); [reproduction pipeline](Ryan_Qu/Phase_single_digit_BB/single_digit_BB_reproduce/reproduction_pipeline/README.md) | [E0–E4 ablation results](Ryan_Qu/Phase_single_digit_BB/Single_Digit_Bounding_Box_Result/README.md) | [E3 best.pt](Ryan_Qu/Phase_single_digit_BB/single_digit_BB_model_weight/best.pt) |
| Digit recognition | [Stage III](Jiwoo_Hong/Phase_reading_from_single_BB/README.md); [recognition inference](Jiwoo_Hong/Phase_reading_from_single_BB/integration/README.md) | [Recognition results](Jiwoo_Hong/Phase_reading_from_single_BB/Recognition_Results/README.md) | [best_model.pt](Jiwoo_Hong/Phase_reading_from_single_BB/integration/best_model.pt) |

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

## End-to-End Evaluation

The complete pipeline achieved **85.71% exact-reading accuracy (180 / 210)** on
the supplied evaluation set. All 210 images are included in the denominator:
29 returned an incorrect reading and one failed at digit localization. The
set comprises 111 reviewed samples and 99 manually labeled Phase II test
samples. Worker B used confidence 0.25, NMS IoU 0.45, and the geometry filter
with a 65%-of-median-width threshold.

This is an exploratory result, not a fully independent benchmark: 42 images
match Phase I training data and six match its validation data; Phase II
synthetic-data provenance and some Stage III source relationships remain
uncertain. Excluding the 48 confirmed Phase I training/validation overlaps
gives **83.95% (136 / 162)**. The geometry threshold was also chosen using
evaluation examples. See the [end-to-end results and limitations](Jiwoo_Hong/end_to_end/final_results/README.md)
for the full configuration, cohort breakdown, and overlap analysis.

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
