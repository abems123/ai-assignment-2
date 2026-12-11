"""Priority-first responder allocation using plain CSP backtracking."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

from .routing import uniform_cost_search
from .scenario_loader import parse_skills


PRIORITIES = ("Critical", "High", "Medium", "Low")
DEFAULT_COVERAGE_PENALTY = 60.0


@dataclass
class ResponderState:
    responder_id: str
    location: str
    capabilities: set[str]
    available_at: float
    shifts: tuple[tuple[float, float], ...] | None = None

    def is_on_duty(self, time: float) -> bool:
        """Check duty at a time using intervals that include the start and exclude the end."""
        return self.shifts is None or any(start <= time < end for start, end in self.shifts)

    def is_available(self, time: float) -> bool:
        return self.available_at <= time and self.is_on_duty(time)


@dataclass
class Assignment:
    responder_id: str
    incident_id: str
    path: list[str]
    time: float
    arrival_time: float
    completion_time: float
    response_time: float


def initialize_responders(rows: list[dict],
                          shifts: list[dict[str, str]] | None = None) -> list[ResponderState]:
    """Read the supplied locations, capabilities, availability, and duty intervals.

    At time zero, time_until_available is also the absolute availability time
    for an initially Busy responder. Later state updates belong to the simulator.
    A missing roster leaves responders on duty throughout the scenario.
    """
    shifts_by_responder: dict[str, list[tuple[float, float]]] = {}
    for shift in shifts or ():
        responder_id = shift["responder_id"]
        start = float(shift["shift_start"])
        end = float(shift["shift_end"])
        if not (isfinite(start) and isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid shift interval for responder {responder_id}.")
        shifts_by_responder.setdefault(responder_id, []).append((start, end))

    responders = []
    for row in rows:
        availability = row["availability"]
        remaining = float(row["time_until_available"])
        if availability not in ("Available", "Busy"):
            raise ValueError(f"Unknown responder availability: {availability}")
        if not isfinite(remaining) or remaining < 0:
            raise ValueError("Responder availability time must be finite and non-negative.")
        if availability == "Available" and remaining != 0:
            raise ValueError("An Available responder must have zero time_until_available.")

        responder_id = row["responder_id"]
        duty_intervals = None if shifts is None else tuple(shifts_by_responder.get(responder_id, ()))
        responders.append(ResponderState(
            responder_id=responder_id,
            location=row["start_location"],
            capabilities=parse_skills(row["capabilities"]),
            available_at=remaining,
            shifts=duty_intervals,
        ))
    return responders


def feasible_assignments(incident: dict, responders: list[ResponderState],
                         graph: dict, now: float) -> list[Assignment]:
    """Build one incident's responder domain using the operational constraints."""
    timestamp = float(incident["timestamp"])
    if timestamp > now:
        return []  # Future incidents cannot affect the allocation.
    deadline = float(incident["deadline"])
    handling_time = float(incident["time_required"])
    if not isfinite(timestamp) or not isfinite(deadline) or not isfinite(handling_time):
        raise ValueError("Incident times must be finite.")
    if timestamp < 0 or handling_time < 0:
        raise ValueError("Incident timestamps and handling times must be non-negative.")
    required_skills = parse_skills(incident["required_capability"])
    if now > deadline:
        return []  # Even immediate arrival would be too late.

    choices = []
    for responder in responders:
        if not responder.is_available(now):
            continue
        if not required_skills.issubset(responder.capabilities):
            continue
        path, travel_time = uniform_cost_search(graph, responder.location, incident["location"])
        if not path:
            continue
        arrival_time = now + travel_time
        if arrival_time > deadline:
            continue
        choices.append(Assignment(
            responder_id=responder.responder_id,
            incident_id=incident["incident_id"],
            path=path,
            time=now,
            arrival_time=arrival_time,
            completion_time=arrival_time + handling_time,
            response_time=arrival_time - timestamp,
        ))
    return choices


def calculate_target_coverage(predicted_demand: Sequence[float],
                              available_count: int) -> list[float] | None:
    """Give each district its predicted share of the available responders."""
    if not predicted_demand or any(not isfinite(value) or value < 0 for value in predicted_demand):
        return None
    total_demand = sum(predicted_demand)
    if not isfinite(total_demand):
        return None
    if total_demand == 0:
        # With zero demand everywhere, give each district the same share.
        return [available_count / len(predicted_demand)] * len(predicted_demand)
    return [available_count * (value / total_demand) for value in predicted_demand]


def allocate_responders(pending_incidents: list[dict], responders: list[ResponderState],
                        graph: dict, now: float, *,
                        predicted_demand: Sequence[float] | None = None,
                        district_by_location: Mapping[str, int] | None = None,
                        coverage_penalty: float = DEFAULT_COVERAGE_PENALTY) -> list[Assignment]:
    """Find the best immediate dispatch batch without changing input state.

    Variables are known, pending incidents. Domains contain feasible responder
    assignments, plus leaving the incident unassigned for now. A responder may
    appear at most once in a batch. The caller supplies only unhandled incidents
    and current responder positions/availability; future timestamps are filtered.

    Maximize Critical count, then High, Medium, and Low. For equal counts,
    minimize total response time plus the cost of lost district coverage.
    The coverage penalty is measured in seconds per unit of shortfall.
    """
    if not isfinite(now) or now < 0:
        raise ValueError("Allocation time must be finite and non-negative.")
    if not isfinite(coverage_penalty) or coverage_penalty < 0:
        raise ValueError("The coverage penalty must be finite and non-negative.")
    responder_ids = [responder.responder_id for responder in responders]
    if len(responder_ids) != len(set(responder_ids)):
        raise ValueError("Responder identifiers must be unique.")

    # Future incidents are excluded before their priorities or capabilities are read.
    known_incidents = []
    for incident in pending_incidents:
        if float(incident["timestamp"]) <= now:
            known_incidents.append(incident)
    incident_ids = [incident["incident_id"] for incident in known_incidents]
    if len(incident_ids) != len(set(incident_ids)):
        raise ValueError("Known incident identifiers must be unique.")

    domains = []
    priority_indices = []
    for incident in known_incidents:
        if incident["priority"] not in PRIORITIES:
            raise ValueError(f"Unknown incident priority: {incident['priority']}")
        priority_indices.append(PRIORITIES.index(incident["priority"]))
        domains.append(feasible_assignments(incident, responders, graph, now))

    targets = None
    district_by_responder = {}
    available_coverage = []
    if predicted_demand is not None and district_by_location is not None and coverage_penalty > 0:
        # Count only responders who are free and on duty at this dispatch time.
        available = [responder for responder in responders if responder.is_available(now)]
        targets = calculate_target_coverage(predicted_demand, len(available))
        if targets is not None:
            available_coverage = [0] * len(targets)
            for responder in available:
                district = district_by_location[responder.location]
                if not 0 <= district < len(targets):
                    raise ValueError("A responder's district is outside the demand forecast.")
                district_by_responder[responder.responder_id] = district
                available_coverage[district] += 1

    chosen = []
    used_responders = set()
    counts = [0, 0, 0, 0]
    best_score = None
    best_assignments = []

    def backtrack(index, total_response_time):
        nonlocal best_score, best_assignments
        if index == len(domains):
            cost = total_response_time
            if targets is not None:
                # Dispatching a responder removes them from their current district's coverage.
                remaining = available_coverage.copy()
                for assignment in chosen:
                    remaining[district_by_responder[assignment.responder_id]] -= 1
                shortfall = sum(max(0, target - count) for target, count in zip(targets, remaining))
                # An empty district adds two extra units of shortfall.
                cost += coverage_penalty * (shortfall + 2 * remaining.count(0))

            # Compare real incidents served before considering time or coverage costs.
            score = tuple(counts) + (-cost, -total_response_time)
            if best_score is None or score > best_score:
                best_score = score
                best_assignments = list(chosen)
            return

        priority_index = priority_indices[index]
        for assignment in domains[index]:
            if assignment.responder_id in used_responders:
                continue
            chosen.append(assignment)
            used_responders.add(assignment.responder_id)
            counts[priority_index] += 1
            backtrack(index + 1, total_response_time + assignment.response_time)
            # Undo this choice before trying another combination.
            counts[priority_index] -= 1
            used_responders.remove(assignment.responder_id)
            chosen.pop()

        # Unassigned is a valid domain value, not a decision to drop the incident forever.
        backtrack(index + 1, total_response_time)

    backtrack(0, 0.0)
    return best_assignments
