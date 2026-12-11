"""Exercise the documented entry point and read its exported plans from disk."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from ers.bayesian import infer_road_beliefs, most_likely_road_status
from ers.hmm import infer_historical_traffic, initialize_traffic_beliefs
from ers.routing import build_routing_graph
from ers.scenario_loader import load_scenario
from ers.validation import validate_plan


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "data" / "assignment_2" / "incident_generator.py"


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.project = Path(temporary.name) / "project"
        cls.project.mkdir()
        shutil.copy2(ROOT / "run.py", cls.project / "run.py")
        shutil.copytree(ROOT / "ers", cls.project / "ers", ignore=shutil.ignore_patterns("__pycache__"))
        assignment_one = Path("data") / "assignment_1" / "scenarios" / "Scenario1"
        shutil.copytree(ROOT / assignment_one, cls.project / assignment_one,
                        ignore=shutil.ignore_patterns("outputs"))

        # Generate the numbered days where the CLI looks for them.
        cls.scenarios = cls.project / "Scenarios"
        subprocess.run(
            [sys.executable, "-B", str(GENERATOR), "--seed", "42", "--training", "6",
             "--output", str(cls.scenarios)],
            check=True, stdout=subprocess.DEVNULL, timeout=30,
        )

    def test_all_scenario_commands_export_valid_plans_and_statistics(self):
        for number in range(1, 7):
            with self.subTest(scenario=number):
                result = subprocess.run([sys.executable, "-B", "run.py", str(number)],
                                        cwd=self.project, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("plan validation passed", result.stdout)
                scenario = load_scenario(self.scenarios / f"Scenario{number}")
                road_beliefs = infer_road_beliefs(
                    scenario.city_graph, scenario.road_reports, scenario.road_probabilities
                )
                statuses = {road: most_likely_road_status(belief) for road, belief in road_beliefs.items()}
                history = infer_historical_traffic(
                    scenario.city_graph, scenario.traffic_observations, scenario.traffic_probabilities
                )
                traffic = initialize_traffic_beliefs(scenario.city_graph, history,
                                                    scenario.traffic_probabilities)
                graph = build_routing_graph(scenario.city_graph, statuses, traffic)
                folder = self.project / "outputs" / "assignment_2" / f"scenario{number}"
                plan = json.loads((folder / "plan.json").read_text())
                checked = validate_plan(plan, scenario, graph)
                self.assertTrue(checked)
                text = (folder / "statistics.txt").read_text()
                self.assertIn(f"Incidents handled: {len(checked)} of {len(scenario.incidents)}", text)
                self.assertIn("seconds", text)

    def test_run_a_newly_generated_scenario_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario = Path(directory) / "Generated day"
            generated = subprocess.run(
                [sys.executable, "-B", str(GENERATOR), "--seed", "42", "--output", str(scenario)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(generated.returncode, 0, generated.stderr)
            result = subprocess.run(
                [sys.executable, "-B", str(self.project / "run.py"), scenario.name],
                cwd=directory, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("plan validation passed", result.stdout)
            plan = json.loads((scenario / "outputs" / "plan.json").read_text())
            statistics = (scenario / "outputs" / "statistics.txt").read_text()
            self.assertTrue(plan)
            self.assertIn(f"Incidents handled: {len(plan)}", statistics)

    def test_entrypoint_is_independent_of_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(self.project / "run.py"), "1"],
                                    cwd=directory, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((Path(directory) / "outputs").exists())
            self.assertTrue((self.project / "outputs" / "assignment_2" / "scenario1"
                             / "statistics.txt").exists())

    def test_route_inspection_and_invalid_scenario(self):
        scenario = Path("data") / "assignment_1" / "scenarios" / "Scenario1"
        result = subprocess.run([sys.executable, "-B", "run.py", str(scenario), "--route", "N1", "N2"],
                                cwd=self.project, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Route: N1 -> H1 -> N2", result.stdout)
        self.assertIn("79.399 s", result.stdout)
        for arguments in ([], ["0"], ["-1"]):
            result = subprocess.run([sys.executable, "-B", "run.py", *arguments],
                                    cwd=self.project, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
