"""Check penalty selection and evaluation with a fixed demand checkpoint."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("The coverage tuning tests require PyTorch.")

import torch

from ers.coverage_tuning import main, select_best_trial
from ers.dl.model import DemandModel


def write_scenario(directory: Path) -> None:
    directory.mkdir(parents=True)
    files = {
        "city_graph.json": json.dumps({
            "nodes": [{"id": "S", "x": 0, "y": 0}, {"id": "T", "x": 5000, "y": 0},
                      {"id": "A", "x": 5100, "y": 0}],
            "roads": [{"from": "S", "to": "A", "distance": 1, "speed": 1},
                      {"from": "T", "to": "A", "distance": 2, "speed": 1}],
        }),
        "road_probabilities.json": json.dumps({
            "weather_prior": {"Clear": 1},
            "road_status_given_weather": {"Clear": {"Open": 1, "Congested": 0, "Blocked": 0}},
        }),
        "traffic_probabilities.json": json.dumps({"initial": {"Low": 1, "Medium": 0, "High": 0}}),
        "road_reports.csv": "from,to,weather,source,reported_status\n",
        "observed_traffic.csv": "from,to,observation_nr,traffic_observation\n",
        "responders.csv": "responder_id,start_location,capabilities,availability,time_until_available\n"
                          "Fast,S,Medical,Available,0\nFar,T,Medical,Available,0\n",
        "incidents.csv": "incident_id,location,priority,deadline,required_capability,timestamp,time_required\n"
                         "First,A,High,5,Medical,0,30\nSecond,S,Critical,1,Medical,1,1\n",
    }
    for name, contents in files.items():
        (directory / name).write_text(contents, encoding="utf-8")


class CoverageTuningTests(unittest.TestCase):
    def test_selection_prioritizes_deadlines_then_average_response_time(self):
        trials = [
            {"penalty": penalty, "statistics": {
                "incidents_total": 10,
                "deadlines_met_percentage": percentage,
                "average_response_time": average,
            }}
            for penalty, percentage, average in ((0, 80, 0), (10, 90, 8), (20, 90, 5), (30, 90, 6))
        ]
        self.assertEqual(select_best_trial(trials)["penalty"], 20)

    def test_tune_and_evaluate_use_their_own_splits_and_preserve_results(self):
        with TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            validation = root / "Scenarios"
            evaluation = root / "Evaluation"
            write_scenario(validation / "Scenario1")
            write_scenario(validation / "Scenario2")
            write_scenario(evaluation / "Scenario1")
            (validation / "splits.csv").write_text(
                "scenario,split\nTrainDay,training\nScenario1,validation\nScenario2,validation\n",
                encoding="utf-8",
            )
            (evaluation / "splits.csv").write_text(
                "scenario,split\nScenario1,evaluation\nUnusedDay,validation\n", encoding="utf-8",
            )

            # The first call can go to either responder. The forecast favors keeping Fast at S.
            model = DemandModel(hidden_size=4, input_size=2)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.network[4].bias.fill_(-15)
                model.network[4].bias[0] = 10
            checkpoint = root / "tuned_demand_model.pt"
            torch.save({
                "config": {"hidden_size": 4, "input_size": 2, "prediction_window": 1800},
                "model_state_dict": model.state_dict(),
            }, checkpoint)
            original_checkpoint = checkpoint.read_bytes()

            tuning_output = root / "tuning"
            tune_args = ["tune", "--scenarios-dir", str(validation), "--checkpoint", str(checkpoint),
                         "--output-dir", str(tuning_output)]
            main(tune_args)
            config = tuning_output / "coverage_penalty.json"
            selection = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual(selection["coverage_penalty"], 10)
            self.assertEqual(len(selection["validation_scenarios"]), 2)
            tuning_report_path = tuning_output / "coverage_report.txt"
            tuning_report = tuning_report_path.read_text(encoding="utf-8")
            aggregate = tuning_report.split("Aggregate results\n")[1].split("\n\n")[0].splitlines()[1:]
            self.assertEqual([int(row.split(" | ")[1]) for row in aggregate], [0, 10, 20, 30, 40, 50, 60, 80, 100])
            self.assertIn("Baseline | 0 | 2/4 | 2 | 2/4 (50.000%)", tuning_report)
            self.assertIn("Penalty 10 | 10 | 4/4 | 0 | 4/4 (100.000%)", tuning_report)
            self.assertIn("Scenario2 | 2/2", tuning_report)

            saved_config = config.read_bytes()
            eval_output = root / "evaluation_results"
            main(["evaluate", "--scenarios-dir", str(evaluation), "--config", str(config),
                  "--output-dir", str(eval_output)])
            evaluation_report = (eval_output / "coverage_report.txt").read_text(encoding="utf-8")
            self.assertIn("Baseline | 0 | 1/2 | 1 | 1/2 (50.000%)", evaluation_report)
            self.assertIn("Selected | 10 | 2/2 | 0 | 2/2 (100.000%)", evaluation_report)
            self.assertNotIn("Penalty 20", evaluation_report)

            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                main(tune_args)
            self.assertIn("Output directory already exists", errors.getvalue())
            self.assertEqual(tuning_report_path.read_text(encoding="utf-8"), tuning_report)
            self.assertEqual(config.read_bytes(), saved_config)
            self.assertEqual(checkpoint.read_bytes(), original_checkpoint)


if __name__ == "__main__":
    unittest.main()
