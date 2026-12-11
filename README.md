# Assignment 2 — Emergency Response System

Run the commands below from the project root with your Python virtual environment active. [Assignment brief](docs/Assignment2.pdf)

## Run the baseline

Generate the `Scenarios` bundle using the command in the training section, then run its first day.

```bash
python run.py 1
```

The simulator releases incidents at their timestamps and dispatches responders who are free, on duty, and qualified for the call. It validates the plan and writes `plan.json` and `statistics.txt` to `outputs/assignment_2/scenario1/`.

## Train the demand model

With the default settings, the model uses the district and timestamp of the last ten released incidents to predict incident counts for each of the six districts over the next 30 minutes.

1. **Install PyTorch.**

   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Generate 96 training days and 24 validation days.**

   ```bash
   python data/assignment_2/incident_generator.py --seed 42 --training 96 --validation 24 --output Scenarios
   ```

   The generator creates 120 scenario folders under `Scenarios/`. It writes each day's split to `Scenarios/splits.csv`. Choose a fresh output directory for another generation run.

3. **Train the model.**

   ```bash
   python -m ers.dl.simulation --scenarios-dir Scenarios --output outputs/assignment_2/demand_model.pt
   ```

   The trainer uses the days marked `training` in `splits.csv`. The configuration sets the prediction window, learning rate, batch size, epoch count, and random seed. [Training settings](ers/dl/config.json)

   The run prints training mean squared error (MSE). The checkpoint at `outputs/assignment_2/demand_model.pt` records the trained weights, settings, training days, and loss summary. The accompanying `demand_model_report.txt` shows the training results and marks validation as pending.

If your generated days are already in `data/assignment_2/scenarios`, run `python -m ers.dl.simulation` to train from that folder.

## Validate the demand model

Run validation with the same scenario bundle and checkpoint you used for training.

```bash
python -m ers.dl.simulation validate --scenarios-dir Scenarios --checkpoint outputs/assignment_2/demand_model.pt
```

If the files are in the default locations, run `python -m ers.dl.simulation validate`. The command prints the number of validation examples, the checkpoint's training MSE, and the validation MSE and MAE. It adds these results to `demand_model_report.txt` beside the checkpoint. A custom checkpoint name gets its own `<checkpoint-stem>_report.txt` file.

### How validation works

1. **Load the trained checkpoint.** Restore the weights and use the checkpoint's input size to set the incident history length.

   ```python
   from pathlib import Path

   from ers.dl.model_trainer import ModelTrainer
   from ers.scenario_loader import read_json

   scenarios_dir = Path("Scenarios")
   city_graph = read_json(scenarios_dir / "Scenario1" / "city_graph.json")
   trainer, config = ModelTrainer.from_checkpoint(
       Path("outputs/assignment_2/demand_model.pt"), city_graph=city_graph
   )
   ```

2. **Prepare the validation data.** Read the days marked `validation` in `splits.csv`. The loader checks their names against the checkpoint's training days. Use the forecast window stored in the checkpoint.

   ```python
   X_val, y_val = trainer.prepare_validation_data(scenarios_dir, config["prediction_window"])
   ```

   `X_val` contains incident histories. `y_val` contains the actual incident counts for each district over the forecast window.

3. **Score the prepared tensors.** Pass the two tensors to the trainer to measure the restored model's errors.

   ```python
   mse, mae = trainer.validate(X_val, y_val)
   ```

MSE averages the squared prediction errors. MAE averages their magnitudes and is measured in incidents per district per forecast window. Use the same validation days and forecast window when comparing checkpoints. [Validation method](ers/dl/model_trainer.py)

`ModelTrainer` holds the shared model and preprocessor. Its `train()` method calls the optimizer loop in `training.py`, and its validation methods use `validation.py` to read the held-out days and compute errors. [Training code](ers/dl/training.py) · [Validation code](ers/dl/validation.py)

## Tune the demand model

Run the grid search on the scenario bundle used for training and validation.

```bash
python -m ers.dl.tuning --scenarios-dir Scenarios
```

The default grid tries 324 combinations of input size, hidden size, learning rate, epoch count, and batch size. Each trial trains a fresh model on the training days and measures MSE and MAE on the same validation days. The lowest validation MSE wins. The checkpoint `outputs/assignment_2/tuned_demand_model.pt` contains the winning weights and settings. The accompanying report lists every trial's scores. [Grid search](ers/dl/tuning.py)

Pass candidate values directly to run a smaller grid. Pass a new output filename to keep previous checkpoints.

```bash
python -m ers.dl.tuning --scenarios-dir Scenarios --input-sizes 20 --hidden-sizes 8 16 --learning-rates 0.001 0.01 --epochs 2 --batch-sizes 32 --output outputs/assignment_2/small_grid_model.pt
```

## Run demand-aware allocation

```bash
python run.py 1 --demand-model outputs/assignment_2/tuned_demand_model.pt --coverage-penalty 60
```

Each district's target is its share of predicted demand multiplied by the number of free, on-duty responders. The simulator scores batches first by how many actual calls they serve at each priority. For equal counts, it adds a cost to the total response time for coverage shortfalls after dispatch. An empty district adds two extra units of shortfall, which helps keep a responder free in each district.

The penalty defaults to 60 seconds of score per unit of shortfall. Set it to `0` to dispatch by the baseline score. Omit `--demand-model` to run the baseline without loading PyTorch.

## Tune the coverage penalty

```bash
python -m ers.coverage_tuning tune --output-dir outputs/assignment_2/coverage/validation_run_1
```

The tuner runs every day marked `validation` in `Scenarios/splits.csv` with penalties `0, 10, 20, 30, 40, 50, 60, 80, 100`. Penalty `0` uses the baseline. The other trials use forecasts from the already trained `outputs/assignment_2/tuned_demand_model.pt` checkpoint.

The winner meets the highest percentage of deadlines across all incidents. Unhandled incidents count as misses. If two penalties meet the same percentage, the lower average response time across handled incidents wins. An exact tie keeps the first penalty in the list.

The run directory contains `coverage_report.txt` with aggregate results, per-scenario results, and elapsed times, and `coverage_penalty.json` with the selected penalty and checkpoint information. Choose a new `--output-dir` for each run or omit it to create a unique directory automatically. Use `--scenarios-dir` and `--checkpoint` to point to other inputs.

## Final independent evaluation

Generate eight held-out evaluation days with seed `74`.

```bash
python data/assignment_2/incident_generator.py --seed 74 --evaluation 8 --output FinalEvaluation
```

Compare the baseline and the saved penalty on those days.

```bash
python -m ers.coverage_tuning evaluate --scenarios-dir FinalEvaluation --config outputs/assignment_2/coverage/validation_run_1/coverage_penalty.json
```

The trained DL checkpoint and the coverage penalty selected on validation (`100`) stay frozen throughout the evaluation. Both policies run on the same incidents and start from the same responder roster.

Generated scenario folders stay out of version control because the generator commands and seeds documented here reproduce them.

The saved report contains aggregate and per-scenario results and execution times. [Final evaluation report](outputs/assignment_2/coverage/evaluate-95scaj57/coverage_report.txt)

## Run the tests

Run the full suite from the project root with PyTorch installed.

```bash
python -m unittest discover -s tests -v
```

The tests cover training, validation, model grid search, dispatch constraints, coverage penalty selection, and evaluation with a saved configuration.
