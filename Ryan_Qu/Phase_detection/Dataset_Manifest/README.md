# Stage I Dataset Selection

`stage1_original_selection.json` records the frozen 2,400 training, 400 validation, and 800 test image and segmentation-mask pairs selected from the Dryad dataset. Each record identifies the original image and mask and its assigned split.

The OBB conversion script uses this file to prepare the same Stage I subset. It contains paths and metadata, not the image or mask files themselves.
