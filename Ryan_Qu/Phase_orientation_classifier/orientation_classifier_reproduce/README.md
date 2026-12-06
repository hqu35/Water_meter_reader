# Orientation classifier

- `data.py`: prepares and loads the full-meter orientation dataset. `prepare()` reads a CSV containing image paths, binary labels, sources, source-group IDs, and label evidence, then creates a seeded group-level train/validation/test split. `verify_manifest()` checks split assignments, group isolation, and image hashes. `load_dataset()` loads the requested split and produces two samples per image: the original and a 180-degree rotation with the label inverted. It resizes and pads images to 224 × 224, applies the model normalization, and applies brightness/contrast jitter only during training. The current Colab workflow uses the existing frozen split rather than calling `prepare()`.
- `model.py`: ViT-Small architecture and image preprocessing.
- `train.py`: CUDA training, validation-based checkpoint selection and training curves.
- `evaluate.py`: CUDA evaluation of the selected checkpoint on the test split.
- `inference.py`: orientation prediction and optional 180-degree correction.
- `requirements.txt`: Python dependencies used by the Colab notebook.
- `test_data.py`: tests for group-level splitting and label checks.

Run modules from `Phase_orientation_classifier`, for example `python -m orientation_classifier_reproduce.train MANIFEST OUTPUT` and `python -m orientation_classifier_reproduce.evaluate OUTPUT`. Training and evaluation require CUDA. The Colab notebook is in the parent directory. The existing split manifest must reference accessible full-meter image paths; historical local paths are not automatically portable to Colab.
