# Digit localization and recognition worker

`reading_worker.py` connects the Phase II YOLO-Pose model and Stage III
recognizer. It applies confidence 0.25 and the shared geometry filter,
including the exploratory 65%-of-median-width rule.

Run the smoke test from the repository root after installing the Phase II and
Stage III dependencies:

```bash
python Reilly_Tom/reading_worker.py --test --device cpu
```

The test runs one blank image and ten sample register crops from
`test_images/`. It checks the output format; it does not verify reading
accuracy because these samples do not have reading labels.
