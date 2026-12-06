# E0: Real-Only Baseline

## Training data

| Source | Images | Training share |
| --- | ---: | ---: |
| Real | 524 | 100% |
| Diffusion | 0 | 0% |
| Graphics | 0 | 0% |
| **Total** | **524** | **100%** |

This fresh Colab run used the prepared real-data splits: 524 training, 40 validation, and 100 test images. The team-labeled digit windows include both equal-spacing generated and manually adjusted annotations. The run used `yolo26n-pose.pt`, seed 42, 640-pixel images, batch size 16, patience 20, and disabled horizontal and vertical flips. It completed all 45 epochs on a Tesla T4. The run is a fresh 45-epoch training schedule, not the earlier 100-epoch E0 run.

## Test results

| Metric | Value |
| --- | ---: |
| Box mAP50 | 99.50% |
| Box mAP50–95 | 80.94% |
| Pose mAP50 | 99.50% |
| Pose mAP50–95 | 99.47% |

These are single-digit localization metrics on the real 100-image test split, not recognition or end-to-end reading accuracy. See [test metrics](colab_run_20261206/test/test_metrics.json) for full precision and recall.

## Files

- [Training and validation plots](colab_run_20261206/training/results.png) and [epoch history](colab_run_20261206/training/results.csv).
- [Training configuration](colab_run_20261206/training/args.yaml).
- [Test evaluation plots and prediction examples](colab_run_20261206/test/), including confusion matrices and PR curves.
- `colab_run_20261206/training/weights/best.pt` and `last.pt`: original checkpoints, plus periodic epoch checkpoints in the same directory. The saved best checkpoint's validation metrics match epoch 40 in `results.csv`; the checkpoint itself is stripped of an epoch index. These `.pt` files are present locally but ignored by the current Git rules.
- No separate console training log was included in the downloaded archive.

E0 uses real training images only. The synthetic experiments use LoRA training and generation references with overlap against the shared validation/test images; the shared test set is therefore not independent for the diffusion-based comparisons. See the [overall ablation README](../../README.md) for this limitation.
