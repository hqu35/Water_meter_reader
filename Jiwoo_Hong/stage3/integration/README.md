# Stage III inference handoff

[best_model.pt](best_model.pt) is the original epoch-3 checkpoint from the five-epoch ImageNet-initialized ResNet-18 and one-layer Transformer run. It contains the complete model state in the `model` field. The file is 53,235,199 bytes (50.77 MiB).

```text
SHA-256  35fda0da6723b9fb5ddd39c00abe53720439f74e615a26bb7d2a4bcc8fabfc4d
```

## Run the example

Check out the PR #4 branch, `jiwoo/stage3-register-recognition`. From the repository root, run the commands below in a Python 3.12 environment.

```bash
python -m pip install -r Jiwoo_Hong/stage3/requirements.txt
python Jiwoo_Hong/stage3/integration/infer.py --crops /path/to/ordered-digit-crops
```

The example loads the checkpoint on CPU, uses the training code's normalization and runs inference in evaluation mode. The checkpoint contains the full weights, so inference initialization needs no separate pretrained download.

## Stage II to Stage III contract

- Provide **five or six whole-wheel crops** from one upright, rectified register, in physical left-to-right order. Name the leftmost crop `0.png`, then `1.png` through `4.png` or `5.png`. Stage II should fit each crop to a **32-pixel-wide by 64-pixel-high** RGB canvas with aspect-preserving resize and centered black padding. This example uses the crops as supplied.
- The input tensor is float32 with shape **`(B, N, 3, 64, 32)`**, where `N` is the crop count (or the padded slot count in a batch). Convert RGB pixels to [0, 1], then normalize each channel with ImageNet mean **(0.485, 0.456, 0.406)** and standard deviation **(0.229, 0.224, 0.225)**. The example applies this once. For mixed five- and six-digit batches, pad on the right and pass a boolean `(B, N)` mask with `True` for real slots.
- The model returns **`(B, N, 10)` raw logits** with class indices 0–9. Take `argmax(dim=-1)` and concatenate the real slot predictions in order. The CLI emits JSON containing the reading as a string (including leading zeros), integer digits in slot order, and the logits tensor shape. An example output is `{"reading":"00123","digits":[0,0,1,2,3],"logits_shape":[1,5,10]}`.

Use [infer.py](infer.py) as the minimal loading and preprocessing reference. For repeated calls in a connected process, load the model once and reuse it.
