# Single-Digit Bounding Box: Ablation Results

This experiment studies how real, diffusion-generated, and graphics-generated training images affect single-digit localization. All runs use YOLO26n-Pose with one digit-slot class and four keypoints ordered TL, BL, BR, TR. A predicted axis-aligned box supports detection; the keypoints describe the digit-window quadrilateral.

## Training data composition

Percentages describe the number of training images, not digit instances. E0–E4 use the same prepared real validation and test splits: 40 validation images and 100 test images.

| Experiment | Real | Diffusion | Graphics | Total |
| --- | ---: | ---: | ---: | ---: |
| [E0](Ablation_study/E0_real_only/README.md) | 524 (100%) | 0 | 0 | 524 |
| [E1](Ablation_study/E1_real_diffusion/README.md) | 524 (19.4%) | 2,177 (80.6%) | 0 (0.0%) | 2,701 |
| [E2](Ablation_study/E2_real_graphics/README.md) | 524 (63.6%) | 0 (0.0%) | 300 (36.4%) | 824 |
| [E3](Ablation_study/E3_real_diffusion_graphics/README.md) | 524 (17.5%) | 2,177 (72.5%) | 300 (10.0%) | 3,001 |
| [E4](Ablation_study/E4_diffusion_graphics/README.md) | 0 (0.0%) | 2,177 (87.9%) | 300 (12.1%) | 2,477 |

E0 uses only real training data; E1 combines real and diffusion data; E2 combines real and graphics data; E3 combines all three; E4 uses diffusion and graphics without real training images. This is an ablation of data composition, not digit-recognition accuracy.

## Training and evaluation

The final E0 real-only run was trained and evaluated in Google Colab;
its notebook and dataset preparation steps are available for reproduction.
E1–E4 ran on CHTC. Hardware, scheduling, random variation and the E1
resume history can affect comparisons; the CHTC workflow is a fresh-run
adaptation rather than a guaranteed exact replay.

The completed E0–E4 runs used a pretrained `yolo26n-pose.pt` model, 640-pixel image size, batch size 16, seed 42, patience 20, up to 45 epochs, and disabled horizontal and vertical flips. Hardware and run arguments are recorded in each experiment's configuration or training arguments. E1 resumed after an earlier 100-epoch schedule; a fresh 45-epoch run will not exactly reproduce its trajectory. The model is evaluated on the fixed real test split.

| Experiment | Box mAP50 | Box mAP50–95 | Pose mAP50 | Pose mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| E0 | 99.50% | 80.94% | 99.50% | 99.47% |
| E1 | 99.50% | 80.97% | 99.50% | 99.33% |
| E2 | 99.50% | 80.61% | 99.50% | 99.46% |
| E3 | 99.50% | 80.44% | 99.50% | 99.47% |
| E4 | 99.47% | 68.97% | 99.47% | 96.43% |

These are localization metrics for boxes (B) and keypoints (P); they are not reading accuracy. See each experiment README for artifacts and exact metric files.


## Data leakage and interpretation

The real validation and test images are not fully independent of synthetic-data generation: the historical audit records that all 40 validation and 100 test images were used in LoRA training; 462 of the 2,177 accepted diffusion images used at least one validation image as a generation reference, and 1,024 used at least one test image as a reference. Those counts can overlap. This directly affects the interpretation of the diffusion-based comparisons (E1, E3, and E4). Graphics atlas source-family overlap also remains unverified.

Visual inspection suggested that generated images vary and are not identical copies. This observation does not establish that leakage or its effect is negligible: related visual features can still be shared. The reported scores are exploratory and may be optimistic. Use an independent real test set excluded from LoRA training and generation references for a generalization claim.

## Files and reproduction

- [E0 real-only retraining](../single_digit_BB_reproduce/reproduction_pipeline/E0_Retrain/README.md): Colab reproduction workflow.

- [Ablation_study/experiment_summary.md](Ablation_study/experiment_summary.md): historical notes; some job-status text is from an earlier snapshot.
- Each E0–E4 folder has its own README linking to training curves, logs, metrics, and checkpoints.
- The final E3 checkpoint for inference is [single_digit_BB_model_weight/best.pt](../single_digit_BB_model_weight/best.pt). Other `.pt` files under the results directory are local and ignored by Git.
- [Reproduction workflow](../single_digit_BB_reproduce/reproduction_pipeline/README.md): CHTC submission, data preparation, training, evaluation, and inference. It is a fresh-run adaptation, not an exact replay.
