# Orientation classifier

- `data.py`: grouped manifests, split validation, image preprocessing and paired 180-degree samples.
- `model.py`: ViT-Small architecture and image preprocessing.
- `train.py`: CUDA training, validation-based checkpoint selection and training curves.
- `evaluate.py`: CUDA evaluation of the selected checkpoint on the test split.
- `inference.py`: orientation prediction and optional 180-degree correction.

Run modules from `Phase_orientation_classifier`, for example `python -m Orientation_Classifier.train MANIFEST OUTPUT` and `python -m Orientation_Classifier.evaluate OUTPUT`. Training and evaluation require CUDA. The Colab notebook is in the parent directory. The existing split manifest must reference accessible full-meter image paths; historical local paths are not automatically portable to Colab.
