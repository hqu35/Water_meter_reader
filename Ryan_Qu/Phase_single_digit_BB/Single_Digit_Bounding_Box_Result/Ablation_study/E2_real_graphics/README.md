# E2: Real + Graphics

## Training data

| Source | Images | Training share |
| --- | ---: | ---: |
| Real | 524 | 63.6% |
| Diffusion | 0 | 0.0% |
| Graphics | 300 | 36.4% |
| **Total** | **824** | **100%** |

The fixed real validation split has 40 images; the real test split has 100 images. See the [overall ablation README](../../README.md) for the shared settings and data-leakage limitations.

## Results and files

- [`outputs.9048965.0/configuration.json`](outputs.9048965.0/configuration.json): actual run settings and environment.
- [`outputs.9048965.0/dataset_counts.json`](outputs.9048965.0/dataset_counts.json): data counts.
- [`outputs.9048965.0/training/results.png`](outputs.9048965.0/training/results.png): training and validation curves, including losses.
- [`outputs.9048965.0/training/results.csv`](outputs.9048965.0/training/results.csv): per-epoch metrics and losses.
- [`outputs.9048965.0/test_metrics.json`](outputs.9048965.0/test_metrics.json): held-out box and pose metrics.
- [`outputs.9048965.0/test/`](outputs.9048965.0/test/): evaluation visualizations.
- `outputs.9048965.0/training/weights/best.pt` and `last.pt`: validation-selected and last checkpoints, available locally but ignored by Git.
- `live/`: saved intermediate checkpoints where present; these are historical local artifacts, not necessarily a completed run.

