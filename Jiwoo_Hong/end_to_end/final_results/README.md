# Task C final end-to-end evaluation

## Findings and limitations

On the supplied 210-image manifest, the fixed end-to-end pipeline achieved **85.71% full-register exact match (180/210)**. Accuracy was **81.98% on reviewed111 (91/111)** and **89.90% on phase2test (89/99)**. Of the 30 incorrect outcomes, 29 were returned readings that differed from the manifest and one was a Worker B failure after localization retained only four digit windows. Worker A returned an upright crop for every image. The 89.90% phase2test score includes **42 images with exact file hashes in the Stage I detector’s training selection**. The Stage III audit found no training matches among the 111 images with a recognition source ID. The 99 phase2test images lack a crosswalk from full-photo IDs to recognition crop IDs, so Stage III overlap remains unresolved there. These scores describe the supplied benchmark and have limited value as estimates of performance on independent images.

| Subset | Images | Exact matches | Exact match | Wrong readings | Worker A failures | Worker B failures | Input failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 210 | 180 | 85.71% | 29 | 0 | 1 | 0 |
| reviewed111 | 111 | 91 | 81.98% | 19 | 0 | 1 | 0 |
| phase2test | 99 | 89 | 89.90% | 10 | 0 | 0 | 0 |

An exact match requires the complete predicted string to equal the final manifest reading, including leading zeros. Every manifest row stays in the denominator. There were 210 unique manifest IDs, original-image IDs, paths and archived file hashes. The one Worker B failure was `reviewed111__train15711` (expected `000054`). The repository sample photo produced `00489` and a 102 × 378 × 3 upright crop. That smoke test is separate from the 210 scored examples. [Worker messages](worker_messages.txt)

![End-to-end exact match and failure breakdown](end_to_end_outcomes.png)

[Full per-image predictions and overlap evidence](predictions.jsonl) · [Summary metrics and failure counts](summary.json) · [Representative outcomes figure](representative_outputs.png) · [Representative outcomes as JSON](representative_outputs.json)

## Accuracy after Stage I overlap exclusions

These are post hoc calculations from the saved predictions. Exclusions use exact PNG file-hash matches to the Stage I **detector** selection. All 42 training matches and all six validation matches occur in `phase2test`. No image matches both splits, so excluding their union removes 48 unique images. The four detector test matches in `reviewed111` stay in the analysis.

| Stage I exclusions | Overall | reviewed111 | phase2test |
| --- | ---: | ---: | ---: |
| Training only (42 images) | 142/168 (84.52%) | 91/111 (81.98%) | 51/57 (89.47%) |
| Validation only (6 images) | 174/204 (85.29%) | 91/111 (81.98%) | 83/93 (89.25%) |
| Training and validation (48 unique images) | 136/162 (83.95%) | 91/111 (81.98%) | 45/51 (88.24%) |

The single Worker B failure in `reviewed111` stays in every denominator. Worker A and input failures remain zero. Training and validation exposures are separate categories. The filtered scores still have unresolved Stage III provenance for every retained `phase2test` image and possible Stage II exposure. The Stage III audit found no training matches among the 111 `reviewed111` cases checked. [Exclusion counts and failure breakdown](stage1_overlap_sensitivity.json)

To reproduce this table using the committed predictions:

```bash
python -m Jiwoo_Hong.end_to_end.summarize_final \
  --saved-predictions Jiwoo_Hong/end_to_end/final_results/predictions.jsonl \
  --output /absolute/path/to/output
```

## Overlap evidence

- **Stage I detection.** Joined archived PNG SHA-256 values against the frozen detector selection. In phase2test, 42 photos matched detector training files and six matched validation files. Four reviewed111 photos matched detector test files. The 42 training matches are confirmed end-to-end training overlap. [Stage I detector source selection](../../../Ryan_Qu/Phase_detection/Dataset_Manifest/stage1_original_selection.json)
- **Stage III recognition.** Verified the dataset ZIP and all three split-manifest hashes against the original run configuration. Of the 111 reviewed111 recognition IDs, 72 join to the Stage III test split and 39 are absent from all three manifests. None join to train or validation. The original recognition JPGs for all 111 IDs also yielded zero exact file or decoded-RGB matches against the 7,292 training JPGs and 811 validation JPGs. This audit cannot detect near-duplicates, alternate crops, or the same meter in another photo. Four readings in the joined Stage III test manifest differ from the final reference. Scoring uses the supplied final reading for every row.
- **Stage II localization.** The team documented that the fixed real Phase II validation and test images were used in the LoRA training that supported diffusion data generation for E3. The available provenance does not establish row-by-row membership for the final archive’s phase2test cohort, so the extent of that exposure here is unverified. [Stage II provenance and limitations](../../../Ryan_Qu/Phase_single_digit_BB/Single_Digit_Bounding_Box_Result/README.md)

## Evaluation configuration

Inference used the worker and pipeline code at [`a0e49560df825d9f3011c5f4fda5db77d7a5bab7`](https://github.com/hqu35/Water_meter_reader/commit/a0e49560df825d9f3011c5f4fda5db77d7a5bab7). The run used `Manus_Kumer.register_worker.RegisterWorker` and `Reilly_Tom.reading_worker.ReadingWorker` on macOS arm64 CPU. Worker A used confidence 0.25, IoU 0.70, size 640 and 3% crop margin. Worker B used confidence 0.25, IoU 0.45 and its default size of 640. Input decoding applied PIL EXIF transposition before conversion to RGB uint8. The workers and thresholds were used as checked in. No compatibility patch, weight change, tuning or retraining was required.

| Stage | Repository-relative checkpoint |
| --- | --- |
| Detection | `Ryan_Qu/Phase_detection/Detection_Model_Weight/best.pt` |
| Orientation | `Ryan_Qu/Phase_orientation_classifier/Orientation_Weight/best.pt` |
| Localization | `Ryan_Qu/Phase_single_digit_BB/single_digit_BB_model_weight/best.pt` |
| Recognition | `Jiwoo_Hong/Phase_reading_from_single_BB/integration/best_model.pt` |

The recognition checkpoint matches the original epoch-3 best checkpoint byte for byte. The config records model, dataset and manifest hashes, package versions and effective settings. [Evaluation config](evaluation_config.json)

## Reproduce the run

From the root of the follow-up branch, with Python 3.12, install the same dependencies and point `INPUTS` at the directory with the four input archives. Keep the input data and output scratch directory outside the checkout.

```bash
python -m pip install -r Jiwoo_Hong/Phase_reading_from_single_BB/requirements.txt \
  -r Ryan_Qu/Phase_detection/environment_setup/requirements-stage1-obb.txt \
  timm==1.0.31 matplotlib==3.11.2

INPUTS=/absolute/path/to/archives
OUTPUT=$(mktemp -d)
unzip -q "$INPUTS/merged_e2e_dataset.zip" -d "$OUTPUT"
python -m Jiwoo_Hong.end_to_end.run_final \
  --dataset-root "$OUTPUT/merged_e2e_dataset" \
  --archive "$INPUTS/merged_e2e_dataset.zip" \
  --output "$OUTPUT/inference"
python -m Jiwoo_Hong.end_to_end.summarize_final \
  --inference-output "$OUTPUT/inference" \
  --stage3-archive "$INPUTS/stage_recognition_shared_dataset.zip" \
  --dryad-recognition-archive "$INPUTS/recognition.zip" \
  --original-training-bundle "$INPUTS/stage3-training-and-orientation.zip" \
  --output "$OUTPUT/final_results"
```

The runner validates the manifest and extracted files against the ZIP, uses the cohort prefixes for grouping, and runs each worker once per eligible row. The summarizer uses saved predictions for the tables, figures and overlap audit without rerunning inference. On a follow-up commit the config records that checkout’s SHA. The measured commit above identifies the worker and evaluation code used for the reported inference.
