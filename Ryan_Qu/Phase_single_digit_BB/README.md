# Single-Digit Bounding Box Localization

This phase uses a YOLO-Pose model to locate individual digit windows in a rectified water-meter register. Each detection includes four keypoints in TL, BL, BR, TR order.

- [Reproduction workflow](single_digit_BB_reproduce/reproduction_pipeline/README.md): dataset preparation, CHTC training, evaluation, and inference.
- [Ablation results](Single_Digit_Bounding_Box_Result/README.md): E0–E4 experiment settings, metrics, and limitations.
- [Geometry filtering](single_digit_BB_reproduce/reproduction_pipeline/README.md#digit-window-geometry-filter): Phase II post-processing used after pose inference.
- [E3 model weight](single_digit_BB_model_weight/best.pt): trained checkpoint for localization.
- `Training_dataset/`: local real, diffusion, and graphics training datasets; ignored by Git.

E0 was retrained and evaluated in Google Colab; E1–E4 ran on CHTC.
See the results README for reproduction details and limitations.
