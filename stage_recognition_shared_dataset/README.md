# Stage III recognition dataset

Each split contains one directory per register; files `0.png`, `1.png`, and so on follow left-to-right digit-window order. Split JSON files store register ID, author reading as a string, digit count, author half-word flag, and derived carry count.

Each lossless RGB PNG is 64 pixels high by 32 wide. Images use the author's reversed flag, the existing four-corner perspective rectifier, aspect-preserving resizing, and centered black padding. Decode as RGB and convert to the numerical range expected by your model.

The original training registers were split by register into 7,292 train and 811 validation using seed 42 and proportional stratification by digit count, half-word flag, and inferred carry count. The original test split is preserved. No identical corrected pixels cross the original train/test boundary.

The half-word flag is register-level; it does not provide per-digit rolling-state labels. Carry count is inferred as one plus the number of trailing nines in the reading, capped by the digit count; it is not a verified rolling-state label. Five six-digit records with inconsistent reading lengths were excluded by user request; see the delivery report.
