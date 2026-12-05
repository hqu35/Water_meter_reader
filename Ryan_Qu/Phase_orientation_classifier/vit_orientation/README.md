# Historical orientation utilities

- `reconstruct.py`: reconstruct full-meter images from Dryad images and masks, and propose crop-to-frame orientation matches.
- `restore_review_data.py`: restore full-image labels from historical review lineage.
- `test_data.py`: tests for grouped splitting and label checks in `Orientation_Classifier.data`.
- `requirements.txt`: dependencies for the current orientation notebook.

The current dataset already contains the images and split manifest, so reconstruction is not part of training. See `../Orientation_Classifier/README.md` and the Colab notebook for the current code.
