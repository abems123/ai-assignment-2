"""Check forecast errors, held-out day selection, and checkpoint validation."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from math import log
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("The demand-model tests require PyTorch.")

import torch
from torch import nn

from ers.dl.model import DemandModel
from ers.dl.simulation import main
from ers.dl.validation import read_validation_days, validate_model, validation_scenarios


class ValidationMetricsTests(unittest.TestCase):
    def test_validation_measures_exact_errors_with_weights_frozen(self):
        model = nn.Linear(2, 2, bias=False)
        nn.init.eye_(model.weight)
        initial_weight = model.weight.detach().clone()
        forward_modes = []
        hook = model.register_forward_pre_hook(
            lambda module, inputs: forward_modes.append((module.training, torch.is_grad_enabled()))
        )
        self.addCleanup(hook.remove)

        mse, mae = validate_model(model, nn.MSELoss(),
                                  torch.tensor([[4.0, 7.0]]), torch.tensor([[7.0, 7.0]]))

        self.assertEqual((mse, mae), (4.5, 1.5))
        self.assertEqual(forward_modes, [(False, False)])
        torch.testing.assert_close(model.weight, initial_weight, rtol=0, atol=0)
        self.assertIsNone(model.weight.grad)

    def test_validation_rejects_empty_data(self):
        with self.assertRaisesRegex(ValueError, "at least one validation example"):
            validate_model(nn.Identity(), nn.MSELoss(), torch.empty(0, 2), torch.empty(0, 2))

    def test_validation_rejects_a_mismatched_target_shape(self):
        with self.assertRaisesRegex(ValueError, "match the shape"):
            validate_model(nn.Identity(), nn.MSELoss(), torch.tensor([[4.0, 7.0]]),
                           torch.tensor([[7.0]]))


class ValidationDaysTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.manifest = self.directory / "splits.csv"
        self.manifest.write_text(
            "scenario,split\nTrainDay,training\nValidationDay,validation\nEvalDay,evaluation\n",
            encoding="utf-8",
        )
        self.validation_day = self.directory / "ValidationDay"
        self.validation_day.mkdir()
        self.incidents = self.validation_day / "incidents.csv"
        self.incidents.write_text("location,timestamp\nN1,100\n", encoding="utf-8")

    def test_only_validation_incident_files_are_read(self):
        self.assertEqual(validation_scenarios(self.directory), [self.validation_day])
        self.assertEqual(list(read_validation_days(self.directory, {"TrainDay"})),
                         [[{"location": "N1", "timestamp": "100"}]])

    def test_training_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "lists ValidationDay as training"):
            read_validation_days(self.directory, {"ValidationDay"})

    def test_manifest_needs_a_validation_day(self):
        self.manifest.write_text("scenario,split\nTrainDay,training\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No validation days"):
            validation_scenarios(self.directory)

    def test_validation_command_uses_checkpoint_history_and_forecast_window(self):
        graph = {"nodes": [{"id": "N1", "x": 0, "y": 0}, {"id": "N2", "x": 5000, "y": 0}]}
        (self.validation_day / "city_graph.json").write_text(json.dumps(graph), encoding="utf-8")

        for saved_input_size, history_size in ((None, 10), (4, 2)):
            with self.subTest(saved_input_size=saved_input_size):
                history = "".join(f"N1,{timestamp}\n" for timestamp in range(history_size))
                self.incidents.write_text("location,timestamp\n" + history + "N2,20\n", encoding="utf-8")

                # Zero weights give Softplus(0) = log(2) predictions in each district.
                model = DemandModel(hidden_size=4, input_size=2 * history_size)
                for parameter in model.parameters():
                    nn.init.zeros_(parameter)
                config = {"hidden_size": 4, "prediction_window": 5}
                if saved_input_size is not None:
                    config["input_size"] = saved_input_size
                checkpoint = self.directory / f"model_{history_size}.pt"
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "training_scenarios": ["TrainDay"],
                    "final_training_mse": 6.25,
                }, checkpoint)
                saved_bytes = checkpoint.read_bytes()

                arguments = ["simulation", "validate", "--scenarios-dir", str(self.directory),
                             "--checkpoint", str(checkpoint)]
                output = StringIO()
                with patch("sys.argv", arguments), redirect_stdout(output):
                    main()

                # The call at 20s is outside the first forecast window.
                # The second window starts at 20s and has no later calls.
                self.assertIn("Validated 2 examples", output.getvalue())
                self.assertIn("Checkpoint training MSE 6.2500", output.getvalue())
                self.assertIn(f"Validation MSE {log(2) ** 2:.4f}", output.getvalue())
                self.assertIn(f"Validation MAE {log(2):.4f}", output.getvalue())
                self.assertEqual(checkpoint.read_bytes(), saved_bytes)

                report = (self.directory / f"{checkpoint.stem}_report.txt").read_text(encoding="utf-8")
                self.assertIn(f"History size: {history_size} incidents", report)
                self.assertIn("Forecast window 5 seconds", report)
                self.assertIn("Final MSE 6.2500", report)
                self.assertIn("Validation\n----------\nStatus Complete\nDays 1\nExamples 2", report)
                self.assertIn(f"MAE {log(2):.4f} incidents per district per forecast window", report)


if __name__ == "__main__":
    unittest.main()
