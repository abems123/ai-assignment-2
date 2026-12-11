
import unittest
import tempfile
import math
from pathlib import Path

import torch

from ers.dl.model import DemandModel
from ers.dl.predictor import DemandPredictor


class DemandPredictorTests(unittest.TestCase):

    def setUp(self):
        # Create an independent city graph.
        self.city_graph = {
            "nodes": [
                {"id": "N1", "x": 0, "y": 0},
                {"id": "N2", "x": 5000, "y": 0},
                {"id": "N3", "x": 10000, "y": 0},
                {"id": "N4", "x": 0, "y": 5000},
                {"id": "N5", "x": 5000, "y": 5000},
                {"id": "N6", "x": 10000, "y": 5000},
            ]
        }

        # Create a temporary model checkpoint.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.checkpoint = Path(directory.name) / "model.pt"

        model = DemandModel(hidden_size=4)

        # Set known weights instead of training.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()

            model.network[0].weight[0, 0] = 1.0
            model.network[2].weight[0, 0] = 1.0
            model.network[4].weight[:, 0] = 1.0

        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {
                "hidden_size": 4,
                "prediction_window": 1800
            }
        }, self.checkpoint)

        self.predictor = DemandPredictor(
            self.checkpoint,
            self.city_graph
        )

        self.incidents = [
            {
                "location": "N2",
                "timestamp": str(i * 100)
            }
            for i in range(1, 11)
        ]

    def test_insufficient_incidents(self):
        prediction = self.predictor.predict(
            self.incidents[:9], 1000
        )

        self.assertIsNone(prediction)

    def test_empty_incident_history(self):
        self.assertIsNone(
            self.predictor.predict([], 1000)
        )

    def test_prediction_output(self):
        prediction = self.predictor.predict(
            self.incidents, 1000
        )

        self.assertIsInstance(prediction, list)
        self.assertEqual(len(prediction), 6)

        for value in prediction:
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0)

    def test_checkpoint_input_size_sets_the_incident_history(self):
        model = DemandModel(hidden_size=4, input_size=4)
        checkpoint = self.checkpoint.with_name("short_history.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {"hidden_size": 4, "input_size": 4, "prediction_window": 1800},
        }, checkpoint)
        predictor = DemandPredictor(checkpoint, self.city_graph)

        self.assertIsNone(predictor.predict(self.incidents[:1], 100))
        self.assertEqual(len(predictor.predict(self.incidents[:2], 200)), 6)

    def test_prediction_correctness(self):
        prediction = self.predictor.predict(
            self.incidents, 1000
        )

        # District 1 is normalized to 1 / 5.
        # The final activation is Softplus.
        expected = math.log1p(math.exp(0.2))

        for value in prediction:
            self.assertAlmostEqual(
                value, expected, places=6
            )

    def test_future_incidents_are_ignored(self):
        future_incident = {
            "location": "N6",
            "timestamp": "2000"
        }

        original = self.predictor.predict(
            self.incidents, 1000
        )

        with_future = self.predictor.predict(
            self.incidents + [future_incident], 1000
        )

        self.assertEqual(original, with_future)

    def test_future_incidents_do_not_complete_history(self):
        prediction = self.predictor.predict(
            self.incidents, 900
        )

        self.assertIsNone(prediction)

    def test_only_latest_ten_incidents_are_used(self):
        old_incident = {
            "location": "N6",
            "timestamp": "0"
        }

        original = self.predictor.predict(
            self.incidents, 1000
        )

        extended = self.predictor.predict(
            [old_incident] + self.incidents, 1000
        )

        self.assertEqual(original, extended)

    def test_prediction_changes_with_input(self):
        modified = [
            dict(incident)
            for incident in self.incidents
        ]

        modified[0]["location"] = "N6"

        original = self.predictor.predict(
            self.incidents, 1000
        )

        changed = self.predictor.predict(
            modified, 1000
        )

        self.assertNotEqual(original, changed)

        expected = math.log1p(math.exp(1.0))

        for value in changed:
            self.assertAlmostEqual(
                value, expected, places=6
            )

    def test_unsorted_incidents(self):
        original = self.predictor.predict(
            self.incidents, 1000
        )

        reversed_prediction = self.predictor.predict(
            list(reversed(self.incidents)), 1000
        )

        self.assertEqual(original, reversed_prediction)

    def test_forecast_window_exceeds_day(self):
        prediction = self.predictor.predict(
            self.incidents, 41401
        )

        self.assertIsNone(prediction)

    def test_forecast_window_ends_exactly_at_day_end(self):
        prediction = self.predictor.predict(
            self.incidents, 41400
        )

        self.assertIsNotNone(prediction)

    def test_evaluation_mode_and_gradients(self):
        modes = []

        hook = self.predictor.model.register_forward_pre_hook(
            lambda module, inputs: modes.append(
                (module.training, torch.is_grad_enabled())
            )
        )

        self.addCleanup(hook.remove)

        self.predictor.predict(self.incidents, 1000)

        self.assertEqual(modes, [(False, False)])

    def test_prediction_does_not_update_parameters(self):
        before = {
            name: value.clone()
            for name, value in
            self.predictor.model.state_dict().items()
        }

        self.predictor.predict(self.incidents, 1000)

        after = self.predictor.model.state_dict()

        for name in before:
            torch.testing.assert_close(
                before[name],
                after[name],
                rtol=0,
                atol=0
            )


if __name__ == "__main__":
    unittest.main()
