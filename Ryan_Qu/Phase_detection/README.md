# Stage I: Water Meter Register Detection

Stage I trains and evaluates a YOLO11n-OBB model for locating the register in a water-meter image.

## Run the notebook

Open `stage1_train_and_evaluate_colab.ipynb` in Google Colab or VS Code with a Colab GPU runtime. Set `DATASET_URL` in the first code cell to a public Google Drive sharing link for the original dataset ZIP, then run all cells. The notebook clones the repository when needed, downloads the ZIP, prepares the frozen dataset, trains, and evaluates the resulting best checkpoint.

The original dataset is also available from [Dryad](https://doi.org/10.5061/dryad.7d7wm3860). The ZIP is stored at `Ryan_Qu/shared_dataset/dryad_word_wheel/raw/Word-Wheel_Water_Meter_Dataset.zip`; an existing file is reused.

Training parameters and `RUN_NAME` are in the first code cell. Outputs are stored under `outputs/stage1_obb/<RUN_NAME>/`; use a new run name for another experiment. Colab runtime files are temporary, so download the outputs if you want to keep them.

The detection and rectification implementations are in `register_detection_reproduce/` and `register_rectification/`. Historical results are in [Detection_Result](Detection_Result/README.md).
