# Final End-to-End Notebook

Open [end_to_end.ipynb](end_to_end.ipynb) in Jupyter or VS Code, use Python
3.12, install the dependencies listed in the first code cell, and run the cells
in order. Set `IMAGE_PATH` in that cell to your own water-meter image; leave it
as `None` to use the included sample. Optionally set `GROUND_TRUTH` to the
reading as a string, preserving leading zeros. Single-image inference does not
require the evaluation dataset.

`RUN_FULL_EVALUATION = False` by default: the notebook displays saved metrics
without rerunning all 210 images. Set it to `True` and run all cells to reproduce
the full evaluation. Obtain `merged_e2e_dataset.zip` from the project team and
set `WATER_METER_E2E_ARCHIVE` to its path, or place it at
`data/merged_e2e_dataset.zip` in the repository root.
