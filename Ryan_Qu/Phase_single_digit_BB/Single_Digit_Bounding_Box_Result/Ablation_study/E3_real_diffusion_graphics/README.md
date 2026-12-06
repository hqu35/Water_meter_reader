# E3: Real + Diffusion + Graphics

## Training data

| Source | Images | Training share |
| --- | ---: | ---: |
| Real | 524 | 17.5% |
| Diffusion | 2,177 | 72.5% |
| Graphics | 300 | 10.0% |
| **Total** | **3,001** | **100%** |

The fixed real validation split has 40 images; the real test split has 100 images. See the [overall ablation README](../../README.md) for the shared settings and data-leakage limitations.

## Results and files

- [`outputs.9048966.0/configuration.json`](outputs.9048966.0/configuration.json): actual run settings and environment.
- [`outputs.9048966.0/dataset_counts.json`](outputs.9048966.0/dataset_counts.json): data counts.
- [`outputs.9048966.0/training/results.png`](outputs.9048966.0/training/results.png): training and validation curves, including losses.
- [`outputs.9048966.0/training/results.csv`](outputs.9048966.0/training/results.csv): per-epoch metrics and losses.
- [`outputs.9048966.0/test_metrics.json`](outputs.9048966.0/test_metrics.json): held-out box and pose metrics.
- [`outputs.9048966.0/test/`](outputs.9048966.0/test/): evaluation visualizations.
- `outputs.9048966.0/training/weights/best.pt` and `last.pt`: validation-selected and last checkpoints, available locally but ignored by Git.
- `live/`: saved intermediate checkpoints where present; these are historical local artifacts, not necessarily a completed run.

The repository-tracked inference checkpoint is [single_digit_BB_model_weight/best.pt](../../../single_digit_BB_model_weight/best.pt).
