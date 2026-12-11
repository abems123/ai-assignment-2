"""Event-driven simulation with committed jobs and no automatic return to base."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import isfinite

from .allocation import DEFAULT_COVERAGE_PENALTY, Assignment, ResponderState, allocate_responders


@dataclass
class SimulationResult:
    assignments: list[Assignment]
    unhandled_incident_ids: list[str]
    finish_time: float
    forecasts: list[tuple[float, list[float]]] = field(
        default_factory=list
    )


def run_simulation(
    incidents: list[dict],
    initial_responders: list[ResponderState],
    graph: dict,
    *,
    predict_demand: Callable[[list[dict], float], list[float] | None] | None = None,
    district_by_location: Mapping[str, int] | None = None,
    prediction_window: float | None = None,
    coverage_penalty: float = DEFAULT_COVERAGE_PENALTY,
) -> SimulationResult:
    """Dispatch at incident releases, responder releases, and shift starts.

    Complete all events at one time before allocating jointly. Occupancy covers
    travel and handling. A release moves the unit to the incident location; initial
    Busy releases retain the supplied location. No active job is interrupted.
    """
    responders = deepcopy(initial_responders)
    units = {unit.responder_id: unit for unit in responders}
    if len(units) != len(responders):
        raise ValueError("Responder identifiers must be unique.")
    identifiers = [item["incident_id"] for item in incidents]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Incident identifiers must be unique.")

    # The counter makes equal-time ordering stable without comparing payloads.
    events = []
    counter = 0
    for incident in incidents:
        timestamp = float(incident["timestamp"])
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Incident timestamps must be finite and non-negative.")
        heappush(events, (timestamp, counter, "incident", incident))
        counter += 1
    for unit in responders:
        if not isfinite(unit.available_at) or unit.available_at < 0:
            raise ValueError("Responder availability times must be finite and non-negative.")
        if unit.available_at > 0:
            heappush(events, (unit.available_at, counter, "release",
                              (unit.responder_id, unit.location)))
            counter += 1

    shift_starts = {start for unit in responders for start, _ in unit.shifts or ()}
    if any(not isfinite(start) or start < 0 for start in shift_starts):
        raise ValueError("Shift starts must be finite and non-negative.")
    for start in sorted(shift_starts):
        heappush(events, (start, counter, "shift_start", None))
        counter += 1

    finish_time = 0.0
    pending = []
    assignments = []
    assigned_ids = set()
    released_incidents = []
    forecasts = []
    prediction = None
    forecast_expires_at = float("inf")
    while events:
        now = events[0][0]
        new_incident = False

        while events and events[0][0] == now:
            _, _, kind, payload = heappop(events)

            if kind == "shift_start":
                continue

            finish_time = now

            if kind == "incident":
                pending.append(payload)

                # Track released incidents for demand prediction
                released_incidents.append(payload)
                new_incident = True

            else:
                responder_id, location = payload
                units[responder_id].location = location
                units[responder_id].available_at = now

        # Forecast once after all incidents at this time have arrived.
        if new_incident and predict_demand is not None:
            prediction = predict_demand(released_incidents, now)
            if prediction is not None:
                forecasts.append((now, prediction))
                if prediction_window is not None:
                    forecast_expires_at = now + prediction_window

        if not pending:
            continue
        # Releases and shift starts can reuse the forecast until its window ends.
        selected = allocate_responders(
            pending, responders, graph, now,
            predicted_demand=prediction if now < forecast_expires_at else None,
            district_by_location=district_by_location,
            coverage_penalty=coverage_penalty,
        )
        selected_ids = set()
        for assignment in selected:
            assignments.append(assignment)
            assigned_ids.add(assignment.incident_id)
            selected_ids.add(assignment.incident_id)
            units[assignment.responder_id].available_at = assignment.completion_time
            heappush(events, (assignment.completion_time, counter, "release",
                              (assignment.responder_id, assignment.path[-1])))
            counter += 1
        pending = [item for item in pending if item["incident_id"] not in selected_ids]
        # Zero-duration jobs enqueue a release at this same time. The next loop
        # processes it before advancing, so another job can start immediately.

    unhandled = [item["incident_id"] for item in incidents
                 if item["incident_id"] not in assigned_ids]
    return SimulationResult(assignments, unhandled, finish_time, forecasts)
