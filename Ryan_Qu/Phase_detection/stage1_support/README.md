# Stage I Support Files

These files provide shared geometry, image rotation, configuration, and file
utilities used by register detection and related orientation workflows.

## `geometry.py`

- `ordered_corners(points)` orders a rectangle's four corners consistently,
  with its long side first. It preserves the winding needed for later geometric
  transformations; it does not determine whether the digits are upright.
- `rectangle_from_mask(mask)` fits a minimum-area rotated rectangle around the
  foreground pixel cells of a segmentation mask.
- `mask_is_covered(mask, corners, tolerance)` checks whether that rectangle
  encloses the foreground pixel cells.
- `rotated_iou(first, second)` calculates the exact intersection-over-union of
  two rotated rectangles using polygon clipping.

## `full_image_rectification.py`

- `transform_points(points, matrix)` applies a 2D affine transformation to
  coordinates.
- `rectify_full_image(image, corners)` rotates the whole image on an expanded
  canvas so the register's long axis is horizontal. It returns the rotated
  image, transformed corners, affine matrix, and rotation angle. This geometric
  step does not resolve whether the text is upright or upside down.
- `rotate_180(image, corners)` rotates the whole image and its corners by 180°
  and returns the image, transformed corners, and transformation matrix.

These functions operate on the full image. For the detector-to-horizontal-crop
workflow, see `../register_rectification/`.

## `config.py`

- `CONFIG` loads the active settings from `../configs/stage1_obb.json`.
- `default_root()` and `artifacts_dir(root)` identify the default experiment
  output directory and a run's artifacts directory.
- `dataset_dir(root, dataset_path)` resolves the converted YOLO-OBB dataset;
  `metadata_dir(...)` resolves its metadata folder. An explicit dataset path
  takes precedence; otherwise the shared dataset location is used.
- `write_yaml(root, dataset_path)` writes the YOLO dataset configuration with
  the train, validation, test, and register-class entries.
- `source_archive_path(root)` and `source_selection_path(root)` identify the
  default raw Dryad ZIP and frozen selection manifest.
- `source_files()` and `source_checksums()` list and hash the source files
  recorded for a training run.

## `io.py`

- `read_json(path)` and `write_json(path, value)` load and save JSON files.
- `sha256_file(path)` computes a streaming SHA-256 checksum for a file.
