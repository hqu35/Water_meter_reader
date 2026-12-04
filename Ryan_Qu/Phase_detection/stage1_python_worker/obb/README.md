# Stage I support

`full_image_rectification.py` rotates full images and their coordinates;
`config.py` defines dataset and run paths. `colab.py` is the legacy Colab CLI
transport and remains in place for the planned notebook migration.

Shared rectangle geometry is in `../../auxiliary/geometry.py`. Detector scripts
are in `../../register_detection/`; horizontal cropping is in
`../../register_rectification/`.
