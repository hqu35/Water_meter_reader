# Keyboard-first digit recognition labeling

Four standalone files in `packages/` each contain 125 different real register images and their rectified digit crops. Send each teammate a different `annotator_N.html`. Open it directly in a browser; no server or internet connection is needed. Each page displays all five or six OpenCV perspective-rectified digit crops at three times their native crop dimensions. The original register remains available under “Show original register and digit windows.” The original images, localization labels and split assignments are not modified.

Press **0–9** for a stable digit; **Shift + 0–9** for the transition from that digit to the next (9 rolls to 0); **U** for uncertain. Use **Tab / Shift+Tab** to switch slots, **Left / Right** to change images, **Backspace** to clear, **Ctrl/Cmd+Z** to undo, **E** to export and **I** to import. A complete digit counts as stable even when part of a neighboring digit is visible. Mark rolling only when both digits are partial. Use uncertain if the answer is ambiguous.

Labels autosave in the local browser. Browser storage can be cleared or unavailable: **Export JSON regularly** and before switching computers. Import a saved JSON to restore it. Each annotator must use their assigned file; exports contain image ID, slot ID and the original split.

The seed-539 sample uses 500 distinct images from the 664-image localization dataset. It preserves its existing splits: 395 train, 29 validation, and 76 test images. Annotation and later model selection must respect these splits. The prior diffusion experiment used overlapping real references; this split is not a proven independent evaluation of that synthetic-data experiment.

To merge downloaded teammate exports and build a PyTorch ImageFolder-style dataset:

```bash
python3 merge_export.py --output /path/to/new/classification_dataset /path/to/annotator_1_annotations.json /path/to/annotator_2_annotations.json
```

Class folders use `00`–`19` so alphabetical order matches class IDs; when loading a split with empty classes using torchvision, use `ImageFolder(..., allow_empty=True)` where supported. The script rejects duplicate or mismatched slots, excludes uncertain/unlabeled samples from classifier directories, retains original image-level splits, and writes merged labels and per-class counts. It reports missing rolling classes and rolling classes with fewer than 10 samples; this threshold is a reporting convention, not a statistical guarantee. The four HTML files in `packages/` are required to export their embedded crops. Do not treat initial empty annotations as completed data.

To rebuild the packages, install `opencv-python-headless` and `numpy`, then run `python3 prepare.py --output /path/to/new/packages`. The same seed and inputs reproduce the same selection. Digit crops use OpenCV perspective rectification in TL/BL/BR/TR order without turning vertical digits sideways; the source pose labels already incorporate the earlier orientation alignment.
