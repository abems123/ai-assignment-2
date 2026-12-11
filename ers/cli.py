"""Load one scenario, run the complete system, validate, and save its outputs."""

import argparse
from pathlib import Path

from .allocation import DEFAULT_COVERAGE_PENALTY
from .reporting import format_statistics, write_outputs
from .routing import uniform_cost_search
from .scenario_loader import load_scenario
from .scenario_runner import build_scenario_graph, run_scenario


def main():
    parser = argparse.ArgumentParser(description="Run the Emergency Response System for a scenario.")
    parser.add_argument("scenario", help="Assignment 2 scenario number or path to a scenario directory.")
    parser.add_argument("--route", nargs=2, metavar=("START", "GOAL"),
                        help="Inspect a route instead of running the full simulation.")
    parser.add_argument(
        "--demand-model",
        type=Path,
        default=None,
        help="Use a trained demand model checkpoint to guide allocation."
    )
    parser.add_argument("--coverage-penalty", type=float, default=DEFAULT_COVERAGE_PENALTY,
                        help="Seconds of dispatch cost per unit of coverage shortfall. "
                             "Defaults to %(default)s. Use 0 to disable the penalty.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    try:
        number = int(args.scenario)
    except ValueError:
        scenario_directory = Path(args.scenario).absolute()
        output_directory = scenario_directory / "outputs"
    else:
        if number < 1:
            parser.error("The scenario number must be positive.")
        name = f"Scenario{number}"
        scenario_directory = root / "Scenarios" / name
        output_directory = root / "outputs" / "assignment_2" / name.lower()

    try:
        scenario = load_scenario(scenario_directory)
        graph = build_scenario_graph(scenario)
        if args.route:
            path, travel = uniform_cost_search(graph, args.route[0], args.route[1])
            if path:
                print("Route: " + " -> ".join(path))
                print(f"Estimated travel time (road status and traffic): {travel:.3f} s")
            else:
                print(f"No usable route from {args.route[0]} to {args.route[1]}.")
            return

        predictor = None
        if args.demand_model is not None:
            from .dl.predictor import DemandPredictor

            predictor = DemandPredictor(args.demand_model, scenario.city_graph)

        plan, statistics = run_scenario(
            scenario, graph, predictor=predictor, coverage_penalty=args.coverage_penalty
        )
        write_outputs(output_directory, plan, statistics)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not run the scenario in {scenario_directory}.\n{error}\n")

    print(f"Simulation completed and plan validation passed for {scenario_directory.name}.")
    print(format_statistics(statistics))
    print(f"Saved plan and statistics in {output_directory}")
