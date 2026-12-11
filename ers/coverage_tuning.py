"""Tune the coverage penalty on validation days and evaluate the saved choice."""

import argparse
from hashlib import sha256
import json
from math import inf, isfinite
from os.path import relpath
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from .reporting import aggregate_statistics
from .scenario_loader import load_scenario, read_json, scenarios_for_split
from .scenario_runner import build_scenario_graph, run_scenario


PENALTY_VALUES = (0, 10, 20, 30, 40, 50, 60, 80, 100)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "assignment_2"
RESULT_COLUMNS = "Handled | Unhandled | Deadlines met | Average response (s) | Duration (s)"


def run_trials(scenarios: list[Path], checkpoint: Path,
               policies: list[tuple[str, float]]) -> list[dict]:
    """Run each policy on every supplied day, starting from the same roster."""
    from .dl.predictor import DemandPredictor

    trials = [{"label": label, "penalty": penalty, "scenarios": []} for label, penalty in policies]
    uses_forecast = any(penalty > 0 for _, penalty in policies)
    predictor = None
    predictor_city = None

    for index, path in enumerate(scenarios, 1):
        print(f"Scenario {index}/{len(scenarios)}  {path.name}", flush=True)
        scenario = load_scenario(path)
        graph = build_scenario_graph(scenario)
        # Generated days share a city, so they can share the loaded model.
        if uses_forecast and scenario.city_graph != predictor_city:
            predictor = DemandPredictor(checkpoint, scenario.city_graph)
            predictor_city = scenario.city_graph

        for trial in trials:
            penalty = trial["penalty"]
            started = perf_counter()
            _, statistics = run_scenario(
                scenario, graph, predictor=predictor if penalty > 0 else None,
                coverage_penalty=penalty,
            )
            trial["scenarios"].append({
                "name": path.name,
                "statistics": statistics,
                "duration": perf_counter() - started,
            })

    for trial in trials:
        trial["statistics"] = aggregate_statistics([day["statistics"] for day in trial["scenarios"]])
        trial["duration"] = sum(day["duration"] for day in trial["scenarios"])
    return trials


def select_best_trial(trials: list[dict]) -> dict:
    """Prefer the most deadlines met, then the fastest mean response."""
    if not trials or not trials[0]["statistics"]["incidents_total"]:
        raise ValueError("The validation days contain no incidents to score.")

    def score(trial):
        statistics = trial["statistics"]
        average = statistics["average_response_time"]
        return -statistics["deadlines_met_percentage"], average if average is not None else inf

    return min(trials, key=score)


def _result_row(label: str, statistics: dict, duration: float) -> str:
    total = statistics["incidents_total"]
    on_time = statistics["deadlines_met"]
    percentage = statistics["deadlines_met_percentage"]
    average = statistics["average_response_time"]
    deadlines = "N/A" if percentage is None else f"{on_time}/{total} ({percentage:.3f}%)"
    response = "N/A" if average is None else f"{average:.3f}"
    return (f"{label} | {statistics['incidents_handled']}/{total} | "
            f"{statistics['incidents_unhandled']} | {deadlines} | {response} | {duration:.3f}")


def format_report(split: str, manifest: Path, checkpoint: Path, trials: list[dict],
                  selected_penalty: float, duration: float) -> str:
    title = "Coverage penalty tuning" if split == "validation" else "Coverage penalty evaluation"
    lines = [
        title,
        "=" * len(title),
        f"Checkpoint {checkpoint}",
        f"Split manifest {manifest}",
        f"{split.capitalize()} days {len(trials[0]['scenarios'])}",
        f"Selected penalty {selected_penalty:g}",
        f"Total execution time {duration:.3f} s",
        "",
        "Overall deadline percentages use all incidents. Unhandled incidents are misses.",
        "Average response times use handled incidents. Durations include simulation and plan validation.",
        "",
        "Aggregate results",
        f"Policy | Penalty | {RESULT_COLUMNS}",
    ]
    for trial in trials:
        label = f"{trial['label']} | {trial['penalty']:g}"
        lines.append(_result_row(label, trial["statistics"], trial["duration"]))

    lines.extend(["", "Per-scenario results"])
    for trial in trials:
        lines.extend(["", f"{trial['label']} (penalty {trial['penalty']:g})", f"Scenario | {RESULT_COLUMNS}"])
        for day in trial["scenarios"]:
            lines.append(_result_row(day["name"], day["statistics"], day["duration"]))
    return "\n".join(lines) + "\n"


def _new_output_directory(directory: Path | None, command: str) -> Path:
    if directory is not None:
        if directory.exists():
            raise FileExistsError(f"Output directory already exists. Choose a new directory instead of {directory}.")
        directory.mkdir(parents=True)
        return directory.resolve()

    root = OUTPUT_ROOT / "coverage"
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{command}-", dir=root))


def _config_path(path: Path, directory: Path) -> str:
    # Relative paths let the saved configuration move with the project.
    try:
        return Path(relpath(path.resolve(), directory)).as_posix()
    except ValueError:
        return path.resolve().as_posix()  # Windows paths on different drives.


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tune = commands.add_parser("tune", help="Select a penalty using validation days.")
    tune.add_argument("--scenarios-dir", type=Path, default=PROJECT_ROOT / "Scenarios")
    tune.add_argument("--checkpoint", type=Path, default=OUTPUT_ROOT / "tuned_demand_model.pt")
    evaluate = commands.add_parser("evaluate", help="Compare the saved penalty with the baseline.")
    evaluate.add_argument("--scenarios-dir", type=Path, default=PROJECT_ROOT / "Evaluation")
    evaluate.add_argument("--config", type=Path, required=True, help="Saved coverage_penalty.json.")
    for command in (tune, evaluate):
        command.add_argument("--output-dir", type=Path, help="New directory for this run's results.")
    args = parser.parse_args(argv)

    try:
        tuning = args.command == "tune"
        split = "validation" if tuning else "evaluation"
        scenarios = scenarios_for_split(args.scenarios_dir, split)
        policies = [("Baseline", 0)]
        if tuning:
            checkpoint = args.checkpoint.resolve()
            policies.extend((f"Penalty {value}", value) for value in PENALTY_VALUES if value)
        else:
            selection = read_json(args.config)
            selected_penalty = selection["coverage_penalty"]
            if (isinstance(selected_penalty, bool) or not isinstance(selected_penalty, (int, float))
                    or not isfinite(selected_penalty) or selected_penalty < 0):
                raise ValueError("The saved coverage penalty must be finite and non-negative.")
            config_dir = args.config.resolve().parent
            checkpoint = (config_dir / selection["checkpoint"]).resolve()
            validation_days = {(config_dir / path).resolve() for path in selection["validation_scenarios"]}
            if validation_days.intersection(path.resolve() for path in scenarios):
                raise ValueError("Evaluation scenarios overlap the days used to select the penalty.")
            policies.append(("Selected", selected_penalty))

        checkpoint_digest = sha256(checkpoint.read_bytes()).hexdigest()
        if not tuning and checkpoint_digest != selection["checkpoint_sha256"]:
            raise ValueError("The saved coverage penalty belongs to a different checkpoint.")

        directory = _new_output_directory(args.output_dir, args.command)
        started = perf_counter()
        trials = run_trials(scenarios, checkpoint, policies)
        if tuning:
            selected_penalty = select_best_trial(trials)["penalty"]

        report_path = directory / "coverage_report.txt"
        report = format_report(split, (args.scenarios_dir / "splits.csv").resolve(), checkpoint,
                               trials, selected_penalty, perf_counter() - started)
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write(report)
        if tuning:
            config_path = directory / "coverage_penalty.json"
            selection = {
                "coverage_penalty": selected_penalty,
                "checkpoint": _config_path(checkpoint, directory),
                "checkpoint_sha256": checkpoint_digest,
                "validation_scenarios": [_config_path(path, directory) for path in scenarios],
            }
            with config_path.open("x", encoding="utf-8") as stream:
                json.dump(selection, stream, indent=2)
                stream.write("\n")
            print(f"Saved the selected penalty to {config_path}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(f"Selected coverage penalty {selected_penalty:g}.")
    print(f"Saved the report to {report_path}")


if __name__ == "__main__":
    main()
