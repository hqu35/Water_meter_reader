# EXP18 — YOLO-Pose ablation status

> Historical record: CHTC submission scripts, workers and execution logs were removed during cleanup. References to them below describe the original experiment and are no longer local paths. Retained results, training configurations and model weights remain in their experiment directories. Training input datasets and transfer archives have been removed.

## Shared evaluation

The user confirmed that `/home/hqu35/comfyUI_Batch/flux3_V1/YOLO_Pose_detection_training_set` is the same split used by E0: 524 training, 40 validation, and 100 test images. Real labels are class 0 with AABB and four 2D keypoints in TL, BL, BR, TR order. All source files exist; normalized labels pass format and bounds checks. No identical files were detected across the real splits and graphics images. The original real-data documentation says physical-meter or near-duplicate grouping is not independently established.

## E2 — Real + Graphics

524 real training images + 300 Graphics images; validation and test contain the fixed 40 and 100 real images. Graphics source labels are normalized YOLO-OBB clockwise TL, TR, BR, BL from the original rendering worker; `scripts/prepare_e2.py` converts them to AABB and TL, BL, BR, TR pose labels without changing coordinates. The user explicitly accepted proceeding without identifying the original source of the shared Graphics atlas, so family-level leakage for that atlas remains unverified.

Job: 9040401.0. Ultralytics 8.4.216, PyTorch 2.11.0+cu128; the E0 Colab Ultralytics version is not available here and version equivalence is not verified. The official `yolo26n-pose.pt` checkpoint is under `models/`. Configuration: 45 epochs, image size 640, batch 16, patience 20, seed 42, device 0, fliplr 0, flipud 0, four data loader workers. Output and evaluation remain pending until training finishes. Live `last.pt`, `best.pt`, and `results.csv` are published under `E2_real_graphics/live/`; completed outputs and test metrics return under `E2_real_graphics/outputs.<cluster>.<process>/`. ON_EXIT_OR_EVICT retains results for requeue/resume. Resume on a different machine still needs an actual eviction test.

## Exploratory diffusion ablations and data-leakage limitation

The user explicitly requested proceeding as an exploratory ablation using the existing E0 split despite the confirmed leakage. **The real validation and test sets are not fully independent of the synthetic-data generation process.** The EXP13 Clear-only LoRA was trained on all 40 validation and all 100 test images. Among the 2,177 review-accepted diffusion samples, 462 used at least one validation image as a reference and 1,024 used at least one test image as a reference. These overlaps may inflate evaluation results. These experiments should not be presented as a leakage-free assessment. An independent real-world test set not used in LoRA training or synthetic generation would be appropriate for future evaluation.

EXP17's 73 rejected samples are excluded. Its remaining 2,177 image-label pairs have valid normalized four-corner OBB records. Those boxes originate from pre-generation geometry, were screened for drift, and were not manually redrawn. Original OBB corner order TL, TR, BR, BL is converted to YOLO-Pose TL, BL, BR, TR, with the axis-aligned box derived from the same four corners. No exact duplicate diffusion image files were found.

| Experiment | Training images | Real val / test | HTCondor job |
|---|---:|---:|---|
| E1 Real + Diffusion | 524 + 2,177 = 2,701 | 40 / 100 | 9040433.0 |
| E2 Real + Graphics | 524 + 300 = 824 | 40 / 100 | 9040401.0 |
| E3 Real + Diffusion + Graphics | 524 + 2,177 + 300 = 3,001 | 40 / 100 | 9040475.0 |
| E4 Diffusion + Graphics only | 2,177 + 300 = 2,477 | 40 / 100 | 9040476.0 |

E4 contains no real images in its training list, and uses real validation and test sets. All jobs use the same pretrained checkpoint, training settings, fixed real validation/test files, and training runtime. The exact E0 Colab Ultralytics version remains unknown. Live checkpoints are under each experiment's `live/` directory; returned results, including test metrics, will be under `outputs.<cluster>.<process>/` after exit. Checkpoints use ON_EXIT_OR_EVICT; resumption on a different execution node is not yet verified.

No Recognition CNN, orientation classifier, or source datasets were modified.

All four jobs are currently held at the user’s request. E2 reached epoch 7 under the previous 100-epoch configuration. Its job output was transferred on hold into HTCondor spool. The worker is prepared to update the restored checkpoint epoch limit to 45 before resume, but this change and the resumed training have not yet been verified on an execution node. The partially transferred E2 live/last.pt must not be used as a checkpoint. E3 and E4 replacements require GPU compute capability >= 7.5 because their original attempts failed on P100.
