# Digit-window geometry filter

`geometry_filter.py` provides `filter_digit_windows(detections)` for the
Phase II-to-III integration. Apply it after YOLO Pose inference and before
sorting and rectifying digit windows. Each detection contains `score`,
`box` as `[xmin, ymin, xmax, ymax]`, and `quad` as four points in
TL, BL, BR, TR order, all in register-image pixels. It returns original
indices to keep and a dictionary of rejected indices and reasons. The reproduction pipeline `inference.py` calls the filter automatically.
Other integration workers must call it themselves; it does not load models
or perform recognition.

Settings: confidence >= 0.25; minimum width 65% of the same image's median
predicted box width. The original conservative rules also check validity,
minimum size and aspect ratio at 30% of their medians, vertical displacement
at 0.85 median heights, and near-duplicate boxes at IoU > 0.75. No digit count
is forced. Fewer than three proposals skip the median geometry rules.

The 65% width threshold was chosen after inspecting seven samples in the
111-image end-to-end evaluation set. It is exploratory and was not selected
on an independent validation set. It can remove real narrow or distorted
windows. The earlier 91/111 result at confidence 0.70 on that set, after four label corrections,
is not an unbiased estimate of generalization.
