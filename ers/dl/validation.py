"""Read held-out incident days and score the model's forecasts."""

from collections.abc import Collection, Iterator
from pathlib import Path

import torch
from torch import nn

from ers.scenario_loader import read_csv, scenarios_for_split


def validation_scenarios(scenarios_dir: Path) -> list[Path]:
    """Return the scenario folders marked validation in splits.csv."""
    return scenarios_for_split(scenarios_dir, "validation")


def read_validation_days(scenarios_dir: Path,
                         training_scenarios: Collection[str] = ()) -> Iterator[list[dict[str, str]]]:
    """Yield incidents from validation days after checking the training scenario names."""
    scenarios = validation_scenarios(scenarios_dir)
    overlap = {path.name for path in scenarios}.intersection(training_scenarios)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise ValueError(f"The checkpoint already lists {names} as training days.")

    return (read_csv(path / "incidents.csv") for path in scenarios)


def validate_model(model: nn.Module, loss_function: nn.Module, X_val: torch.Tensor,
                   y_val: torch.Tensor) -> tuple[float, float]:
    """Return the mean squared and mean absolute errors on prepared examples."""
    if len(X_val) == 0:
        raise ValueError("Provide at least one validation example.")

    model.eval()
    with torch.no_grad():
        predictions = model(X_val)
        if predictions.shape != y_val.shape:
            raise ValueError("Validation targets must match the shape of the predictions.")
        mse = loss_function(predictions, y_val).item()
        mae = (predictions - y_val).abs().mean().item()

    return mse, mae
