# Assignment 2 — Emergency Response System

Run the commands from the repository root with Python 3.10 or later. [Assignment brief](docs/Assignment2.pdf)

- [Run the baseline](#run-the-baseline) to simulate one day and inspect its plan.
- [Reproduce the submitted evaluation](#reproduce-the-submitted-evaluation) to compare the baseline with the saved model.
- [Train and evaluate a new model](#train-and-evaluate-a-new-model) to reproduce the training and tuning workflow.

## Run the baseline

**Generate the scenarios first.** This creates 96 training days and 24 validation days in `Scenarios/`, with the split for each day recorded in `Scenarios/splits.csv`. If `Scenarios/` already contains this bundle, skip generation.

```bash
python data/assignment_2/incident_generator.py --seed 42 --training 96 --validation 24 --output Scenarios
```

Run the first day with the baseline policy. The baseline uses Python's standard library.

```bash
python run.py 1
```

The simulator releases incidents at their timestamps and dispatches responders who are free, on duty, and qualified for the call. It validates the plan and writes `plan.json` and `statistics.txt` to `outputs/assignment_2/scenario1/`.

## Reproduce the submitted evaluation

Install the dependencies in your active virtual environment. The learning commands and tests also use these dependencies.

```bash
python -m pip install -r requirements.txt
```

Generate eight held-out days with seed `74`. If `FinalEvaluation/` already contains these days, skip generation.

```bash
python data/assignment_2/incident_generator.py --seed 74 --evaluation 8 --output FinalEvaluation
```

Run the comparison using the committed checkpoint and its saved coverage penalty of `100`. Both policies run on the same incidents with the same starting roster.

```bash
python -m ers.coverage_tuning evaluate --scenarios-dir FinalEvaluation --config outputs/assignment_2/coverage/validation_run_1/coverage_penalty.json
```

The command prints the path to a new `coverage_report.txt`. The submitted report includes the following aggregate results and the breakdown by day. [Submitted evaluation report](outputs/assignment_2/coverage/evaluate-95scaj57/coverage_report.txt)

| Policy | Deadlines met | Mean response time among handled incidents |
| --- | ---: | ---: |
| Baseline | 2,402 / 3,151 (76.230%) | 464.423 s |
| Demand-aware, penalty 100 | 2,400 / 3,151 (76.166%) | 459.116 s |

Keep `Scenarios/` and `FinalEvaluation/` untracked. The generator commands recreate them from their seeds.

## Train and evaluate a new model

Use the `Scenarios/` bundle from [Run the baseline](#run-the-baseline) and install the dependencies from [Reproduce the submitted evaluation](#reproduce-the-submitted-evaluation). The commands below save new checkpoints and reports under `outputs/assignment_2/reproduction/run_01/`. To repeat the workflow, choose an unused run directory and replace `run_01` throughout.

### 1. Train and validate an initial model (optional)

With the default settings, the model uses the district and timestamp of the last ten released incidents to predict incident counts in six districts over the next 30 minutes. Use these commands to try the default settings. [Training configuration](ers/dl/config.json)

```bash
python -m ers.dl.simulation train --scenarios-dir Scenarios --output outputs/assignment_2/reproduction/run_01/demand_model.pt
python -m ers.dl.simulation validate --scenarios-dir Scenarios --checkpoint outputs/assignment_2/reproduction/run_01/demand_model.pt
```

Training uses the days marked `training` in `splits.csv` and saves the weights, settings, and training results. Validation restores that checkpoint and scores the days marked `validation` with the saved history length and forecast window. The commands write their results to `demand_model_report.txt` beside the checkpoint. MSE averages squared prediction errors. MAE averages absolute errors in incidents per district per forecast window. [Training and validation code](ers/dl/simulation.py)

### 2. Tune the demand model

The full grid trains a fresh model for each of 324 combinations and saves the one with the lowest validation MSE. The search varies history length, hidden size, learning rate, epoch count, and batch size. The submitted grid took about five hours. [Grid search code](ers/dl/tuning.py) · [Submitted model report](outputs/assignment_2/tuned_demand_model_report.txt)

```bash
python -m ers.dl.tuning --scenarios-dir Scenarios --output outputs/assignment_2/reproduction/run_01/tuned_demand_model.pt
```

For a quick check, run this four-trial grid. Use `small_grid_model.pt` in the next two steps if you choose this command.

```bash
python -m ers.dl.tuning --scenarios-dir Scenarios --input-sizes 20 --hidden-sizes 8 16 --learning-rates 0.001 0.01 --epochs 2 --batch-sizes 32 --output outputs/assignment_2/reproduction/run_01/small_grid_model.pt
```

### 3. Try demand-aware allocation (optional)

Run the tuned checkpoint on the second generated day with a penalty of `60`. This writes the plan and statistics to `outputs/assignment_2/scenario2/`.

```bash
python run.py 2 --demand-model outputs/assignment_2/reproduction/run_01/tuned_demand_model.pt --coverage-penalty 60
```

Each district's coverage target is its share of predicted demand multiplied by the number of free, on-duty responders. The simulator scores batches first by how many actual calls they serve at each priority. For equal counts, it adds a penalty to the total response time for coverage shortfalls after dispatch. An empty district adds two units of shortfall. A penalty of `0` gives the baseline score.

### 4. Tune the coverage penalty

Pass the checkpoint produced by the grid search. The tuner runs the validation days with penalties `0, 10, 20, 30, 40, 50, 60, 80, 100`. It selects the highest percentage of deadlines met, counting unhandled incidents as misses. Ties favor lower mean response time among handled incidents, then the first penalty in the list.

```bash
python -m ers.coverage_tuning tune --scenarios-dir Scenarios --checkpoint outputs/assignment_2/reproduction/run_01/tuned_demand_model.pt --output-dir outputs/assignment_2/reproduction/run_01/coverage_tuning
```

`coverage_tuning/` contains the results in `coverage_report.txt` and the selected penalty and checkpoint checksum in `coverage_penalty.json`.

### 5. Evaluate the selected model and penalty

Use the seed `74` bundle from [Reproduce the submitted evaluation](#reproduce-the-submitted-evaluation). Run this command with the configuration from step 4 to compare against the baseline. Evaluation checks the checksum before running with the saved settings.

```bash
python -m ers.coverage_tuning evaluate --scenarios-dir FinalEvaluation --config outputs/assignment_2/reproduction/run_01/coverage_tuning/coverage_penalty.json --output-dir outputs/assignment_2/reproduction/run_01/evaluation
```

Read `evaluation/coverage_report.txt` inside the run directory for aggregate metrics, results by day, and execution times.

## Run the tests

With the dependencies installed, run the suite from the repository root.

```bash
python -m unittest discover -s tests -v
```

The tests cover dispatch constraints, scenario generation and loading, model training and validation, grid search, coverage penalty selection, and evaluation with a saved configuration.
