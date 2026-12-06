"""Contract and evaluation tests using synthetic fixtures and mock workers."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .evaluate import evaluate, load_examples, load_training_indexes, save_results
from .pipeline import Checkpoints, Pipeline, load_pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((7, 9, 3), dtype=np.uint8)
        self.crop = np.zeros((2, 4, 3), dtype=np.uint8)
        self.register = Mock(spec=["predict", "get_last_debug"])
        self.register.predict.return_value = self.crop
        self.reading = Mock(spec=["predict"])
        self.reading.predict.return_value = "00128"
        self.pipeline = Pipeline(self.register, self.reading)

    def test_delegates_to_workers_and_preserves_leading_zeros(self):
        self.register.get_last_debug.return_value = {"orientation_degrees": 180}
        result = self.pipeline.predict(self.original, debug=True)
        self.assertEqual(result.reading, "00128")
        self.assertIsNone(result.failure_stage)
        self.assertIs(self.register.predict.call_args.args[0], self.original)
        self.assertIs(self.reading.predict.call_args.args[0], self.crop)
        self.register.predict.assert_called_once()
        self.reading.predict.assert_called_once()
        self.assertIs(result.debug["upright_register_rgb"], self.crop)
        self.assertEqual(result.debug["worker_a"]["orientation_degrees"], 180)
        self.assertEqual(result.debug["worker_b"], {})

    def test_invalid_input_does_not_call_workers(self):
        result = self.pipeline.predict(np.zeros((2, 4), dtype=np.uint8))
        self.assertEqual(result.failure_stage, "input")
        self.register.predict.assert_not_called()
        self.reading.predict.assert_not_called()

    def test_register_failures_do_not_call_reading_worker(self):
        for value in (None, self.crop.astype(float), ValueError("no detection")):
            with self.subTest(value=value):
                self.register.predict.side_effect = [value]
                result = self.pipeline.predict(self.original)
                self.assertEqual(result.failure_stage, "worker_a")
                self.assertIsNone(result.reading)
        self.reading.predict.assert_not_called()

    def test_reading_failures_are_reported_separately(self):
        for value in (None, 128, " ", RuntimeError("no digits")):
            with self.subTest(value=value):
                self.reading.predict.side_effect = [value]
                result = self.pipeline.predict(self.original)
                self.assertEqual(result.failure_stage, "worker_b")
                self.assertIsNone(result.reading)

    def test_optional_debug_failure_does_not_affect_reading(self):
        self.register.get_last_debug.side_effect = ValueError("debug unavailable")
        result = self.pipeline.predict(self.original, debug=True)
        self.assertEqual(result.reading, "00128")
        self.assertIn("debug_error", result.debug["worker_a"])

    def test_loader_initializes_both_workers_once_with_configured_paths(self):
        module_a = ModuleType("task_c_worker_a")
        module_b = ModuleType("task_c_worker_b")
        module_a.RegisterWorker = Mock(return_value=self.register)
        module_b.ReadingWorker = Mock(return_value=self.reading)
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / f"{name}.pt" for name in "abcd"]
            for path in paths:
                path.touch()
            with patch.dict(sys.modules, {module_a.__name__: module_a, module_b.__name__: module_b}):
                pipeline = load_pipeline(module_b.__name__, worker_a_module=module_a.__name__,
                                         checkpoints=Checkpoints(*paths), device="cpu")
                for _ in range(2):
                    self.assertEqual(pipeline.predict(self.original).reading, "00128")
            module_a.RegisterWorker.assert_called_once_with(paths[0], paths[1], "cpu")
            module_b.ReadingWorker.assert_called_once_with(paths[2], paths[3], "cpu")
        self.assertEqual(self.register.predict.call_count, 2)
        self.assertEqual(self.reading.predict.call_count, 2)


class EvaluationTests(unittest.TestCase):
    def test_all_rows_and_known_overlaps_are_reported(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for value in range(1, 5):
                Image.new("RGB", (6, 4), (value, 0, 0)).save(root / f"{value}.png")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "file,reading,origin\n1.png,00001,a\n2.png,00002,b\n3.png,00003,c\n"
                "4.png,00004,d\nmissing.png,00005,e\n", encoding="utf-8",
            )
            digest = hashlib.sha256((root / "3.png").read_bytes()).hexdigest()
            index = root / "training.csv"
            index.write_text(f"source_id,sha256\na,\n,{digest}\ne,\n", encoding="utf-8")
            examples = load_examples(manifest, image_field="file", reading_field="reading",
                                     source_id_field="origin")
            register = Mock()
            register.predict.side_effect = lambda image: None if image[0, 0, 0] == 2 else image
            reading = Mock()
            reading.predict.side_effect = ["00001", None, "00009"]
            rows, summary = evaluate(Pipeline(register, reading), examples, root,
                                     training_indexes=load_training_indexes({"stage_3": index}))
            self.assertEqual(summary["exact_match_accuracy"], 1 / 5)
            self.assertEqual(summary["total_examples"], 5)
            self.assertEqual(summary["exact_matches"], 1)
            self.assertEqual(summary["incorrect_readings"], 1)
            self.assertEqual(summary["failure_counts"], {"input": 1, "worker_a": 1, "worker_b": 1})
            self.assertEqual(summary["training_overlap"]["examples_with_known_overlap"], 3)
            self.assertEqual(rows[2]["known_training_overlap"], {"stage_3": ["sha256"]})
            self.assertEqual(rows[4]["known_training_overlap"], {"stage_3": ["source_id"]})
            self.assertEqual(rows[0]["predicted"], "00001")
            self.assertEqual(rows[1]["expected"], "00002")
            self.assertEqual(register.predict.call_count, 4)
            self.assertEqual(reading.predict.call_count, 3)
            output = root / "output"
            save_results(rows, summary, output)
            self.assertEqual(json.loads((output / "summary.json").read_text()), summary)
            self.assertEqual([json.loads(line) for line in
                              (output / "predictions.jsonl").read_text().splitlines()], rows)

    def test_nested_json_fields_and_custom_adapter(self):
        from .evaluate import Example

        with TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text('{"data":{"rows":[{"photo":{"name":"a.png"},"label":"00009"}]}}',
                            encoding="utf-8")
            mapped = load_examples(path, image_field="photo.name", reading_field="label",
                                   records_key="data.rows")
            adapted = load_examples(path, adapter=lambda _: [Example("a.png", "00009")])
            self.assertEqual(mapped, adapted)
            path.write_text('[{"photo":"a.png","label":9}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserve leading zeros"):
                load_examples(path, image_field="photo", reading_field="label")

    def test_decode_error_and_absent_overlap_indexes(self):
        from .evaluate import Example

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "broken.png").write_bytes(b"not a PNG")
            pipeline = Mock()
            rows, summary = evaluate(pipeline, [Example("broken.png", "00123")], root)
            self.assertEqual(rows[0]["failure_stage"], "input")
            self.assertEqual(summary["exact_match_accuracy"], 0)
            self.assertEqual(summary["training_overlap"]["status"], "not_checked")
            self.assertIsNone(summary["training_overlap"]["examples_with_known_overlap"])
            pipeline.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
