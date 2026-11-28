"""Needs trained models: run `python -m mlops.train` first."""

import io
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

os.environ["PREDICTION_LOG"] = os.path.join(tempfile.mkdtemp(), "predictions.jsonl")

import connection_rules as rules  # noqa: E402
import serve  # noqa: E402
from mlops import evaluate, monitor  # noqa: E402
from mlops.features import engineer  # noqa: E402
from mlops.train import fit, validate_data  # noqa: E402


REQUEST = {
    "airport": "DXB", "arrival_terminal": "T1", "departure_terminal": "T2",
    "connection_time_min": 150, "arrival_delay_min": 0, "departure_hour": 14,
    "day_of_week": 5, "is_international": True, "unit_id": "test-user",
}


def call(method, path, body=None):
    data = b"" if body is None else json.dumps(body).encode()
    seen = {}
    chunks = serve.app(
        {"REQUEST_METHOD": method, "PATH_INFO": path,
         "CONTENT_LENGTH": str(len(data)), "wsgi.input": io.BytesIO(data)},
        lambda status, headers: seen.update(status=int(status.split()[0])),
    )
    return seen["status"], b"".join(chunks)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(rules.DATASET_PATH)

    def test_features_never_include_the_answer(self):
        columns = set(engineer(self.data).columns)
        self.assertFalse(columns & {"time_margin_min", "risk_label"})

    def test_preprocessing_rejects_missing_values(self):
        broken = self.data.head(3).copy()
        broken.loc[broken.index[0], "walk_time_min"] = np.nan
        with self.assertRaises(ValueError):
            engineer(broken)

    def test_wrong_labels_stop_training(self):
        broken = self.data.copy()
        broken.loc[0, "risk_label"] = (broken.loc[0, "risk_label"] + 1) % 3
        with self.assertRaises(ValueError):
            validate_data(broken)

    def test_every_imbalance_strategy_fits(self):
        X, y = self.data[rules.FEATURES], self.data["risk_label"]
        for strategy in ("none", "class_weight", "oversample"):
            model = fit("logistic_regression", {"C": 1.0}, strategy, X, y, seed=42)
            self.assertEqual(list(model.classes_), [0, 1, 2])

    def test_gate(self):
        gate = {"min_macro_f1": 0.8, "min_tight_recall": 0.7}
        good = evaluate.metrics([0, 1, 2], [0, 1, 2])
        bad = evaluate.metrics([0, 1, 2], [0, 2, 2])
        self.assertTrue(evaluate.passes_gate(good, gate))
        self.assertFalse(evaluate.passes_gate(bad, gate))

    def test_drift_detects_a_shift(self):
        values = self.data["connection_time_min"]
        self.assertLess(monitor.psi(values, values), 0.01)
        self.assertGreater(monitor.psi(values, values + 100), monitor.DRIFT_ALERT)


class ServiceTests(unittest.TestCase):
    def test_prediction(self):
        status, body = call("POST", "/predict", REQUEST)
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual((result["risk"], result["margin_min"]), ("SAFE", 42))
        self.assertIn(result["model"]["variant"], ("champion", "challenger"))

    def test_impossible_connection(self):
        _, body = call("POST", "/predict", {**REQUEST, "connection_time_min": 10})
        self.assertFalse(json.loads(body)["possible"])

    def test_bad_input_is_a_400(self):
        for change in ({"airport": "XXX"}, {"departure_hour": 24},
                       {"connection_time_min": "150"}, {"is_international": "yes"}):
            self.assertEqual(call("POST", "/predict", {**REQUEST, **change})[0], 400, change)

    def test_pages(self):
        for path in ("/", "/health", "/metrics", "/airports"):
            self.assertEqual(call("GET", path)[0], 200, path)
        self.assertEqual(call("GET", "/nope")[0], 404)

    def test_ab_assignment_is_stable_and_balanced(self):
        arms = [serve.assign_variant(f"user-{i}", share=0.5) for i in range(4000)]
        self.assertEqual(arms, [serve.assign_variant(f"user-{i}", share=0.5) for i in range(4000)])
        self.assertAlmostEqual(arms.count("challenger") / len(arms), 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
