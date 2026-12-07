# Stage III register recognition

This recognizer takes the shared dataset's ordered, rectified digit crops and predicts a reading for each five- or six-digit register. It fine-tunes an ImageNet-pretrained ResNet-18 (IMAGENET1K_V1) on the individual crops. A one-layer Transformer with learned positional embeddings combines the crop features, and a shared 10-class head predicts each digit. The model and loss mask padded positions, and readings retain leading zeros.

Use the original `stage_recognition_shared_dataset.zip`. The training script checks the archive layout, register metadata, crop filenames and dimensions, and register ID separation across the supplied splits. It uses the publisher's 7,292 train, 811 validation, and 2,307 test registers.

## Train in Colab

Open [water_meter_stage3_colab.ipynb](water_meter_stage3_colab.ipynb) in Google Colab and select a GPU runtime. The notebook downloads the public dataset ZIP automatically, checks out the GitHub source, and installs pinned CUDA dependencies in a virtual environment. Training extracts the ZIP automatically. Runs are saved under `/content/stage3_runs/`; download the output before the Colab runtime disconnects.

## Train locally

From this directory, use Python 3.12 and an isolated environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python water_meter_stage3_train.py \
  --archive /path/to/stage_recognition_shared_dataset.zip \
  --output runs/baseline --device auto
```

For CUDA 12.6 wheels on Linux, install from `requirements-colab.txt`. For an already extracted dataset, pass `--data /path/to/stage_recognition_shared_dataset`. The default configuration uses AdamW, a cosine learning-rate schedule, seed 42, and up to 25 epochs with patience 7. The highest validation full-register exact-match accuracy selects the checkpoint, with earlier epochs winning ties. The test split is scored after the selected checkpoint is reloaded. Seeds and dependency versions are recorded. Numerical results can differ across devices and MPS kernels may be nondeterministic.

## Metrics and artifacts

See [recognition results](Recognition_Results/README.md) for the available checkpoint metrics and artifact status.

Each run directory contains `config.json`, `history.json`, `test_metrics.json`, and `best_model.pt`. The configuration records data and source hashes, the runtime and the run arguments. For checkpoint-only evaluation, pass `--eval-only runs/baseline/best_model.pt` and choose a fresh output directory.

| Metric | Definition |
| --- | --- |
| Per-digit accuracy | Correct predictions divided by the number of real digit positions |
| Full-register exact-match accuracy | Registers with every digit correct divided by all evaluated registers |
| Half-word subset accuracy | Full-register exact match among registers flagged `half_word` in the shared dataset |
| Inference latency | Mean, median, and p95 over synchronized batch-one predictions on preloaded test tensors, including the model forward pass and digit argmax |

Latency starts after crop decoding, normalization, and transfer to the chosen device. These measurements cover recognition from supplied crops. The archive and run artifacts stay outside Git history.
