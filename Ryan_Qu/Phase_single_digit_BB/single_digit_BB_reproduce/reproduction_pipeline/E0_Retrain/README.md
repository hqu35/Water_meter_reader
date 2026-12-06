# E0 Real-Only Retraining

Open `E0_Retrain_Colab.ipynb` in Google Colab, choose a GPU runtime, and run all cells. The notebook clones the repository if needed, downloads the shared dataset ZIP, extracts the 524/40/100 real-data splits, trains using the existing 45-epoch E1–E4 workflow, evaluates the best checkpoint on the real test split, and downloads the result ZIP.

The Google Drive link must be publicly accessible. A Colab runtime is temporary; download the ZIP before disconnecting. The training uses early stopping, so it may finish before 45 epochs. Test metrics are exploratory: historical synthetic-data generation used real validation/test images, although E0 uses only real training images.
