"""Prepare and score a scenario the same way for the CLI and batch runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .allocation import DEFAULT_COVERAGE_PENALTY, initialize_responders
from .bayesian import infer_road_beliefs, most_likely_road_status
from .hmm import infer_historical_traffic, initialize_traffic_beliefs
from .reporting import calculate_statistics, make_plan
from .routing import build_routing_graph
from .scenario_loader import Scenario
from .simulation import run_simulation
from .validation import validate_plan

if TYPE_CHECKING:
    from .dl.predictor import DemandPredictor


def build_scenario_graph(scenario: Scenario) -> dict:
    """Infer road and traffic conditions and build the fixed routing graph."""
    road_beliefs = infer_road_beliefs(
        scenario.city_graph, scenario.road_reports, scenario.road_probabilities
    )
    road_statuses = {road: most_likely_road_status(belief) for road, belief in road_beliefs.items()}
    history = infer_historical_traffic(
        scenario.city_graph, scenario.traffic_observations, scenario.traffic_probabilities
    )
    traffic = initialize_traffic_beliefs(scenario.city_graph, history, scenario.traffic_probabilities)
    return build_routing_graph(scenario.city_graph, road_statuses, traffic)


def run_scenario(
    scenario: Scenario,
    graph: dict,
    *,
    predictor: DemandPredictor | None = None,
    coverage_penalty: float = DEFAULT_COVERAGE_PENALTY,
) -> tuple[list[dict], dict]:
    """Start from the scenario's roster and return a validated plan and its statistics."""
    responders = initialize_responders(scenario.responders, scenario.shift_roster)
    forecast_options = {}
    if predictor is not None:
        forecast_options = {
            "predict_demand": predictor.predict,
            "district_by_location": predictor.preprocessor.district_by_location,
            "prediction_window": predictor.prediction_window,
        }
    result = run_simulation(
        scenario.incidents, responders, graph, coverage_penalty=coverage_penalty, **forecast_options
    )
    plan = make_plan(result.assignments)
    checked_assignments = validate_plan(plan, scenario, graph)
    return plan, calculate_statistics(scenario.incidents, checked_assignments)
