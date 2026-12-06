# Phase II Experiment 0 — zero-shot digit OBBs

This is a feasibility experiment, not a training run or a digit-reading metric.
See [EXPERIMENT_0.md](EXPERIMENT_0.md) for the initial results and limitations.
The publisher's [model card](https://huggingface.co/ntarekp/watermeter-yolov8-obb)
describes the stage-two model as a YOLOv8-OBB digit detector trained on cropped,
upscaled register windows. The checkpoint identifies 11 classes: `0`–`9` and
`u` (unclear); its training arguments record `imgsz=416`. Predictions use
Ultralytics 8.4.0, `imgsz=416`, confidence 0.10 and standard class-aware OBB NMS
IoU 0.70. Coordinates refer to the original rectified crop dimensions. No extra
box grouping or deduplication is applied after Ultralytics inference; these are
post-NMS predictions, not raw network logits.

The checkpoint is [stage2_digits.pt](https://huggingface.co/ntarekp/watermeter-yolov8-obb/blob/main/stage2_digits.pt),
pinned to model repository revision `66b856c`; SHA-256:
`f5553aaba25b49b8cab4b74d5b87f0ad68779a889fe19dcbc3139439a0f3ef02`.
It is a third-party pickle-based checkpoint, not a trusted source-code artifact.
The experiment loaded it only in an OS sandbox with network access and user-file
reads blocked, an empty inherited environment, and writes limited to a scratch
directory. The model's file hash was checked before loading. The original run denied access
to user files and the network but allowed reads of other temporary files; a stricter
verification run restricted temporary-file contents to the experiment and Python
environment. This is not a formal security guarantee. Docker was unavailable, so
macOS `sandbox-exec` was used.

## Dataset and outputs

The 100 inputs were selected with seed 20261028 from 375 previously human-reviewed
orientation outputs marked `Correct`, not from the detector's own train/val/test
subset. We reused the already orientation-corrected full images; a trusted Phase I
checkpoint was then run once on each selected full image to obtain its register
crop. Sampling deliberately prioritizes rare dark, reflective, blurry, soil,
stained and clear scenario flags, which overlap; results are not representative
population estimates. A perceptual dHash filter rejects near-identical full images
at Hamming distance <= 2; it does not guarantee all near duplicates are removed.
The model is not trained on these samples in this experiment. Selection relies on
a saved human-review export, and human verdicts are not digit-level ground truth.

`outputs/exp0_pretrained_obb/` is ignored by Git and holds the model checkpoint,
`inputs/`, `selected_samples.json`, `raw_predictions.json`, `visualizations/`,
`evaluation_summary.md`, and `gallery/index.html`. The manifest records original
source paths, hashes, Phase I predicted OBB and affine/crop geometry. The historical gallery supported manual verdicts, notes, filtering, JSON export/import and
browser-local autosave. Manual review counts begin at zero; do not report mAP or
IoU without independently verified digit OBBs.

## Historical experiment

The one-off input preparation, sandbox inference, and gallery scripts for Experiment 0 have been removed. The [experiment record](EXPERIMENT_0.md) retains its results and limitations.

For the current YOLO-Pose reproduction workflow, see [single_digit_BB_reproduce/reproduction_pipeline](single_digit_BB_reproduce/reproduction_pipeline/README.md).
