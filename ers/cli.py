"""Load one scenario, run the complete system, validate, and save its outputs."""

import argparse
from pathlib import Path

from .allocation import DEFAULT_COVERAGE_PENALTY, initialize_responders
from .bayesian import infer_road_beliefs, most_likely_road_status
from .hmm import infer_historical_traffic, initialize_traffic_beliefs
from .reporting import make_plan, calculate_statistics, format_statistics, write_outputs
from .routing import build_routing_graph, uniform_cost_search
from .scenario_loader import load_scenario
from .simulation import run_simulation
from .validation import validate_plan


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
        road_beliefs = infer_road_beliefs(
            scenario.city_graph, scenario.road_reports, scenario.road_probabilities
        )
        road_statuses = {road: most_likely_road_status(belief)
                         for road, belief in road_beliefs.items()}
        history = infer_historical_traffic(
            scenario.city_graph, scenario.traffic_observations, scenario.traffic_probabilities
        )
        traffic = initialize_traffic_beliefs(scenario.city_graph, history, scenario.traffic_probabilities)
        graph = build_routing_graph(scenario.city_graph, road_statuses, traffic)
        if args.route:
            path, travel = uniform_cost_search(graph, args.route[0], args.route[1])
            if path:
                print("Route: " + " -> ".join(path))
                print(f"Estimated travel time (road status and traffic): {travel:.3f} s")
            else:
                print(f"No usable route from {args.route[0]} to {args.route[1]}.")
            return

        responders = initialize_responders(scenario.responders, scenario.shift_roster)
        predict_demand = None
        district_by_location = None
        prediction_window = None

        if args.demand_model is not None:
            from .dl.predictor import DemandPredictor

            predictor = DemandPredictor(args.demand_model, scenario.city_graph)
            predict_demand = predictor.predict
            district_by_location = predictor.preprocessor.district_by_location
            prediction_window = predictor.prediction_window

        result = run_simulation(
            scenario.incidents,
            responders,
            graph,
            predict_demand=predict_demand,
            district_by_location=district_by_location,
            prediction_window=prediction_window,
            coverage_penalty=args.coverage_penalty,
        )
        
        # for timestamp, prediction in result.forecasts:
            # print(f"Time {timestamp}: {prediction}")
            
        plan = make_plan(result.assignments)
        checked_assignments = validate_plan(plan, scenario, graph)
        statistics = calculate_statistics(scenario.incidents, checked_assignments)
        write_outputs(output_directory, plan, statistics)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not run the scenario in {scenario_directory}.\n{error}\n")

    print(f"Simulation completed and plan validation passed for {scenario_directory.name}.")
    print(format_statistics(statistics))
    print(f"Saved plan and statistics in {output_directory}")
