# Stage I tests

Run `python -m unittest discover -s tests -v`. The tests cover OBB conversion,
corner order, padding, crops, training settings, evaluation and inference with
mocked model/GPU calls, and full-image geometry. Colab transport calls are mocked.
Fixture images are synthetic test inputs and are not model-training data.
