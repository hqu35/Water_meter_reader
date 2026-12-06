# Digit localization and recognition worker

`reading_worker.py` connects the Phase II E3 digit localizer to the Stage III
ResNet-18 + Transformer recognizer. Both models are loaded once.

```python
from Reilly_Tom.reading_worker import ReadingWorker

worker = ReadingWorker(localization_weights, recognition_weights, device="cpu")
reading = worker.predict(upright_register_rgb)
```

Input is a nonempty RGB `uint8` NumPy image. The result is a five- or
six-digit string with leading zeros, or `None` if localization or geometry
fails. `get_last_debug()` returns detections, kept indices, rejection reasons,
and any error from the most recent call.

The worker applies Phase II confidence 0.70 and its geometry filter, sorts
keypoints left to right, rectifies each TL–BL–BR–TR quadrilateral, and pads
crops to 64 × 32 (height × width). Stage III performs its own normalization.
The geometry filter's 65% median-width rule is exploratory and may remove
valid narrow digits; see `Ryan_Qu/Phase_single_digit_BB/GEOMETRY_FILTER.md`.

Install OpenCV, NumPy, Pillow, PyTorch, torchvision, and Ultralytics; see the
Phase II and Stage III requirements for their environment versions. The Task C
notebook can import this worker as `Reilly_Tom.reading_worker`.
