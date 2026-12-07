# Orientation Classifier Experiment Results

The ViT-Small classifier predicts whether a geometrically rectified full-meter image is upright or upside down. This experiment fine-tuned the model on a Colab NVIDIA T4 using AdamW.

Training stopped after 16 epochs. The checkpoint selected by validation accuracy is epoch 11, with 98.5380% validation accuracy. The held-out test accuracy is 99.6101% (1,022 / 1,026 orientation samples); its confusion matrix is `[[509, 4], [0, 513]]`, with actual classes as rows and predicted classes as columns.

The grouped test split contains 513 original files; each is evaluated in its original orientation and after a 180-degree rotation. These paired samples are not independent images. The dataset includes Roboflow images with pre-existing resizing and augmentation, so results do not establish accuracy on all meters.

## Training and evaluation plots

![Orientation classifier training and validation curves](training_curves.png)

![Orientation classifier test confusion matrix](confusion_matrix.png)

- `training_curves.png`: training and validation loss and accuracy.
- `confusion_matrix.png`: held-out orientation sample confusion matrix.
- `final_metrics.json`: run configuration, training summary and held-out test metrics.
- `../Orientation_Weight/best.pt`: validation-selected checkpoint.
- `../outputs/orientation_colab_run/`: complete downloaded local run artifacts.
