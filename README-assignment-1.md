# Emergency Response System

An AI-based decision-support system for dispatching emergency responders after a severe storm. The city is represented as a **directed road graph**. The system estimates uncertain road conditions and traffic, finds routes, assigns suitable responders to incidents, and simulates their work over time.

The system uses search, Bayesian reasoning, constraint-based allocation, and Hidden Markov Models (HMMs). The Assignment 2 baseline adds multi-skill dispatch, duty intervals, and timed releases from generated incident data.

## Requirements and libraries

- **Python 3.10 or later.**
- The baseline simulator and incident generator use only Python's standard library.
- Demand-model training requires PyTorch, listed in `requirements.txt`.
- Standard-library modules used include `argparse`, `csv`, `json`, `pathlib`, `dataclasses`, `collections`, `heapq`, `math`, `copy`, and `typing`.
- Tests use the standard-library `unittest` module, together with utilities such as `subprocess` and `tempfile`.

## How to run

From the project root, generate the first Assignment 2 day under `Scenarios/`, then run it by number.

```bash
python data/assignment_2/incident_generator.py --seed 42 --output Scenarios/Scenario1
python run.py 1
```

Numbered runs read `Scenarios/ScenarioN`. The runner simulates the day, validates the dispatch plan, and prints the statistics. Scenario 1 writes these files.

```text
outputs/assignment_2/scenario1/plan.json
outputs/assignment_2/scenario1/statistics.txt
```

To save a run's results separately, generate a day in a fresh directory and pass that directory to the runner.

```bash
python data/assignment_2/incident_generator.py --seed 42 --output Quickstart/Scenario1
python run.py Quickstart/Scenario1
```

A relative scenario path starts from your working directory. With a directory argument, the runner saves both reports in that scenario's `outputs/` folder. To run an Assignment 1 scenario, pass its directory, such as `data/assignment_1/scenarios/Scenario1`.

Use `--route` to display an estimated travel time in seconds.

```bash
python run.py 1 --route N1 N2
```

## Train the Assignment 2 model

Follow the steps to generate the training data, train the demand model, and save its checkpoint. [Assignment 2 README](README.md#train-the-demand-model)

## Project structure

```text
ai-assignment-1/
├── run.py                        # Command-line entry point
├── README.md                     # Installation and execution instructions
├── ers/
│   ├── cli.py                    # Coordinates the full workflow
│   ├── scenario_loader.py        # Loads scenario CSV/JSON files
│   ├── bayesian.py               # Bayesian road-status inference
│   ├── hmm.py                    # HMM forward filtering for traffic
│   ├── travel_times.py           # Road and traffic travel-time estimates
│   ├── routing.py                # Uniform-cost search
│   ├── allocation.py             # Constraint-based responder allocation
│   ├── simulation.py             # Event-driven simulation
│   ├── validation.py             # Independent plan replay and validation
│   └── reporting.py              # JSON plan and text statistics
├── data/
│   ├── assignment_1/scenarios/     # Original scenarios
│   └── assignment_2/              # City data and incident generator
├── outputs/                       # Generated plans and statistics by scenario
├── tests/                         # Automated tests
└── docs/
    ├── Assignment1.pdf
    ├── Assignment2.pdf
    └── development_notes.md      # LLM collaboration and design history
```

Each scenario directory contains `city_graph.json`, `responders.csv`, `incidents.csv`, `road_reports.csv`, `road_probabilities.json`, `observed_traffic.csv`, and `traffic_probabilities.json`. Assignment 2 scenarios also contain `shifts.csv`.

## How the system works

1. **Bayesian reasoning (`ers/bayesian.py`):** Estimates each directed road's probabilities of being `Open`, `Congested`, or `Blocked` from weather and noisy citizen, police, and sensor reports. Unknown weather is marginalized using the weather prior. Report errors are assumed conditionally independent given road status. The most probable status (MAP) is used for planning; exact ties prefer `Blocked`, then `Congested`, then `Open`.
2. **HMM (`ers/hmm.py`):** Performs forward filtering on each directed road's historical traffic observations. The supplied initial distribution is updated with the first observation; subsequent observations are preceded by a transition prediction. Observations are ordered by `observation_nr`, which is **not** a simulation timestamp. Roads without observations use the scenario's supplied initial traffic distribution.
3. **Travel-time estimation (`ers/travel_times.py`):** Converts road and traffic beliefs into fixed estimated road costs, as detailed below.
4. **Search (`ers/routing.py`):** Uses Uniform-Cost Search (Dijkstra-style search with a priority queue) to find the minimum-cost route on the directed graph. Roads estimated as `Blocked` are excluded.
5. **Constraint-based allocation (`ers/allocation.py`)** Uses plain backtracking to assign free, on-duty responders to released incidents. One responder must have every required skill and a route that arrives by the deadline. The allocator maximizes the number handled in priority order (Critical, High, Medium, Low), then minimizes total response time.
6. **Simulation (`ers/simulation.py`)** Reconsiders queued calls at incident releases, responder releases, and shift starts. It processes simultaneous events together before dispatch. Assigned responders stay busy through travel and handling, including work that crosses a shift boundary. They become free at the incident location when the job finishes.
7. **Validation and output (`ers/validation.py`, `ers/reporting.py`):** Replays the plan, checks constraints independently, recalculates timings, and writes the required output files.

### Travel-time rules and assumptions

All distances are in **metres**, speeds in **metres/second**, and times in **seconds**. The assignment specifies these road-status rules:

| Inferred road status | Road-status travel time |
| --- | --- |
| Open | `distance / speed` |
| Congested | `1.5 * distance / speed` |
| Blocked | Unusable (infinite cost) |

The project additionally uses **chosen**, not assignment-prescribed, HMM traffic multipliers:

| Traffic level | Multiplier |
| --- | ---: |
| Low | 1.00 |
| Medium | 1.25 |
| High | 1.50 |

The expected HMM multiplier uses the **full traffic probability distribution**:

```text
expected_multiplier = P(Low)*1.00 + P(Medium)*1.25 + P(High)*1.50
```

**The current implementation takes the larger of the two estimated delays; it does not multiply the road-status and HMM multipliers together:**

```text
base_time       = distance / speed
status_time     = base_time * (1.0 if Open else 1.5 if Congested)
traffic_time    = base_time * expected_multiplier
estimated_time  = max(status_time, traffic_time)
```

`Blocked` remains unusable regardless of HMM traffic. This `max` policy is a **modeling choice** intended to avoid stacking potentially overlapping congestion penalties. It is not explicitly required by the assignment. Both road-status and HMM traffic estimates stay **fixed during simulation**; the program does not sample actual hidden road states or predict new traffic steps as simulation seconds pass.

### Deadline and scheduling semantics

An incident's timestamp is when it becomes known. Its deadline is an **absolute latest arrival time**, not a time allowance after appearance. The handling duration starts upon arrival; completion is allowed after the arrival deadline.

```text
arrival_time     = assignment_start_time + route_travel_time
completion_time  = arrival_time + incident_handling_duration
response_time    = arrival_time - incident_timestamp
```

An assignment is feasible only if `arrival_time <= incident_deadline` and all other operational constraints hold. The CSP optimizes each immediate dispatch batch, not the entire future incident stream.

## Output formats

### `plan.json`

A JSON array with **exactly** the four fields required by the assignment for each assignment:

```json
[
  {
    "responder_id": "R1",
    "incident_id": "I2",
    "path": ["N1", "H1", "N2"],
    "time": 0.0
  }
]
```

`time` is the simulation time at which the responder **starts the assignment**, not the arrival time. Each path lists the directed road-graph locations visited.

### `statistics.txt`

The statistics file includes:

- **Incidents handled:** Number of incidents with a completed assignment.
- **Responders used:** Number of distinct responders dispatched at least once.
- **Average response time:** Mean `(arrival time - incident timestamp)` among **handled** incidents, in seconds; `N/A` when none are handled.
- **Deadlines met:** `(on-time handled incidents / all incidents) * 100%`. **Unhandled incidents count as deadline misses**; `N/A` when the scenario has no incidents.
- **Additional information:** Unhandled count and incident IDs.

The program calculates statistics from the **validated, replayed plan**, not from an unverified prediction.

## Testing and validation

Run the tests from the project root:

```bash
python3 -m unittest discover -s tests -v
```

The test suite covers Bayesian inference, HMM filtering, traffic costs, routing, CSP allocation, event-driven simulation, plan validation, reporting, and command-line execution. The plan validator checks valid road directions and endpoints, responder capabilities and availability, incident visibility, arrival deadlines, repeated assignments, and overlapping responder work.

The shift tests check that queued calls can be dispatched when a shift starts and that responders on active jobs stay busy. The command-line tests validate exported plans for generated Assignment 2 days and exercise both numbered and directory-based runs.

## Assignment 1 results

Results reproduced by running the uploaded code with its current `max` travel-cost policy:

| Scenario | Handled | Unhandled | Responders used | Average response time | Deadlines met |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 / 7 | 1 | 4 | 89.765 s | 85.714% |
| 2 | 9 / 12 | 3 | 7 | 36.982 s | 75.000% |
| 3 | 12 / 20 | 8 | 7 | 628.279 s | 60.000% |

These percentages include unhandled incidents in the denominator. A low average response time alone does not imply that most incidents were handled.

## Limitations and design choices

- Road accessibility and travel costs are based on **inferred** conditions, not observed ground truth. MAP can discard substantial uncertainty about blocking.
- Reports are treated as conditionally independent; correlated reports may overstate confidence.
- Historical HMM beliefs and routing costs remain fixed for the entire simulation. Observation numbers do not specify elapsed simulation seconds.
- The added traffic multipliers and `max` combination rule are assumptions. Different policies can produce very different deadline results.
- Backtracking maximizes the quality of the **current** dispatch batch, not global performance across future incidents. It can also become expensive for larger instances.
- Responder behavior omits patient transport, automatic return-to-base trips, and job interruption. Real-world emergencies may require these.
- Validation checks feasibility **under the chosen estimated costs**. It does not establish true road conditions, global optimality, or real-world success.

## Assignment submission

As required by `docs/Assignment1.pdf`, the GitHub repository should contain all source code, scenario data, this README, and the runnable `run.py` entry point. The **separate submission** is `report.pdf` (maximum three content pages, excluding the title page; one extra page for relevant LLM prompts is permitted). The report must prominently link to the GitHub repository and discuss the approach, AI concepts, LLM collaboration (including the exact first substantive prompt), testing, results, and critical reflection. Invite the two instructors specified in the assignment to the repository before submitting.

The accompanying `docs/development_notes.md` contains development decisions and the LLM interaction record to support the report and oral defence; it does not replace the required PDF report.
