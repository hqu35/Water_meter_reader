# Stage III Digit Recognition Results

The available inference checkpoint is an ImageNet-initialized ResNet-18 with a
one-layer Transformer. It reads ordered, rectified digit crops and predicts
one digit per position. The checkpoint was selected at epoch 3 of the original
five-epoch run; its embedded metrics below are for the **validation set**, not
the test set.

| Validation metric | Result |
| --- | ---: |
| Digit accuracy | 4,188 / 4,266 = 98.17% |
| Exact-register accuracy | 750 / 811 = 92.48% |
| Half-word subset exact-register accuracy | 254 / 298 = 85.23% |
| Cross-entropy loss | 0.07858 |

- [Validation metrics extracted from the checkpoint](validation_metrics.json)
- [Selected inference checkpoint](../integration/best_model.pt)
- [Training and inference documentation](../README.md)

## Training curves and test evaluation

The following figures were recovered from Jiwoo's commit
[`c31ae64`](https://github.com/hqu35/Water_meter_reader/commit/c31ae64adba531b1d9155cb7e990d00b8d264fc8).
The figure labels describe the original five-epoch run and its epoch 3
checkpoint; the underlying training history and test prediction files are
not currently available here for independent verification.

![Stage III training and validation loss](training_validation_loss.png)

![Stage III held-out test digit confusion matrix](digit_confusion_matrix.png)

The confusion-matrix figure reports 11,860 held-out test digit predictions.
This is a digit-level result, not full-register exact-match accuracy.
