# Water Meter Orientation Classifier

This phase uses a ViT-Small classifier to identify whether a geometrically rectified, full water-meter image is upright or upside down. Stage I first rotates the full image until the register is horizontal; this classifier resolves the remaining 0°/180° orientation ambiguity. The input includes the meter housing and surrounding image, not just the register crop.

## Project structure

| Path | Purpose |
| --- | --- |
| [orientation_classifier_reproduce/](orientation_classifier_reproduce/README.md) | Model, data loader, training, evaluation, inference, dependencies, and tests. |
| [orientation_train_and_evaluate_colab.ipynb](orientation_train_and_evaluate_colab.ipynb) | Colab GPU workflow for downloading the dataset, training, and held-out evaluation. |
| [Orientation_Weight/best.pt](Orientation_Weight/best.pt) | Validation-selected checkpoint from the T4 experiment. |
| [Classifier_Experiment_Results/](Classifier_Experiment_Results/README.md) | Training curves, experiment metrics, and result details. |
| `Dataset/Orientation_Classification_3420/` | Local dataset of full-meter images and frozen split manifest; ignored by Git. |
| `Dataset/dataset_2000/` | Local historical register-crop review dataset; ignored by Git. |
| [Dataset/Historical_Data_Preparation/](Dataset/Historical_Data_Preparation/README.md) | Historical full-image reconstruction and label recovery scripts. |
| [PROVENANCE_AUDIT.md](PROVENANCE_AUDIT.md) | Historical image and orientation-label lineage. |
| `outputs/` | Local experiment artifacts and logs; ignored by Git. |

## T4 experiment

The model `vit_small_patch16_224.augreg_in21k_ft_in1k` was fine-tuned on a Colab NVIDIA T4 using AdamW and cross-entropy loss. Training ran for 16 epochs; the checkpoint from epoch 11 was selected by validation accuracy.

| Metric | Result |
| --- | ---: |
| Best validation accuracy | 98.54% |
| Held-out test accuracy | 99.61% |
| Correct test orientation samples | 1,022 / 1,026 |
| Test confusion matrix | `[[509, 4], [0, 513]]` |

Confusion-matrix rows are actual classes and columns are predictions, in the order upright and upside down. The grouped split contains 2,394 training, 513 validation, and 513 test image files. Each file contributes its original orientation and a 180° counterpart; these paired samples are not independent images. The dataset combines reviewed Dryad-derived images and Roboflow images, some of which were resized or augmented before release. Results describe this dataset and do not establish performance on all meters.

See [experiment results](Classifier_Experiment_Results/README.md) for the training curves and detailed metrics.

## Reproduce training and evaluation

Open [the Colab notebook](orientation_train_and_evaluate_colab.ipynb), select a GPU runtime, and run the cells in order. It downloads the prepared dataset, uses its existing grouped split, trains the classifier, and evaluates the validation-selected checkpoint on the held-out test split.

## Run inference

Install the dependencies in [requirements.txt](orientation_classifier_reproduce/requirements.txt). From this directory:

```python
from PIL import Image
from orientation_classifier_reproduce.inference import OrientationPredictor

predictor = OrientationPredictor("Orientation_Weight/best.pt", device="cpu")
with Image.open("rectified_full_meter.png") as image:
    angle, confidence = predictor.predict_orientation(image)
    corrected = predictor.correct_orientation(image)
    print(angle, confidence)  # 0: upright; 180: upside down
```

`correct_orientation` returns a copy or a 180° rotation at the original resolution. Confidence is not a calibrated probability of correctness.
