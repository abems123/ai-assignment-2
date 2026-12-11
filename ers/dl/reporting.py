"""Write a readable training and validation summary beside a checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import timedelta

def write_model_report(checkpoint_path: Path, metadata: dict,
                       validation: dict[str, int | float] | None = None) -> Path:
    config = metadata["config"]

    i = config["input_size"]
    h = config["hidden_size"]
    o = config["output_size"]

    parameter_count = (
        (i * h + h)
        + (h * h + h)
        + (h * o + o)
    )

    lines = [
        "Demand model report",
        "===================",
        f"Checkpoint: {checkpoint_path.name}",
        "",
        "Model configuration",
        "-------------------",
        f"Architecture: {i} -> {h} -> {h} -> {o}",
        f"History size: {i // 2} incidents",
        "Hidden activation: ReLU",
        "Output activation: Softplus",
        f"Trainable parameters: {parameter_count}",
        f"Forecast window {config['prediction_window']:g} seconds",
        "Optimizer: Adam",
        "Loss function: MSE",
    ]
    training_settings = (
        ("Learning rate", config.get("learning_rate")),
        ("Epochs", config.get("epochs")),
        ("Batch size", config.get("batch_size")),
        ("Random seed", config.get("seed")),
    )
    lines.extend(f"{label}: {value}" for label, value in training_settings if value is not None)
    lines.extend([
        "",
        "Training",
        "--------",
        "Status Complete",
    ])
    
    training_days = metadata.get("training_scenarios")
    if training_days is not None:
        lines.append(f"Days {len(training_days)}")

    training_fields = (
        ("Examples", metadata.get("training_examples")),
        ("Epochs", config.get("epochs")),
        ("Batch size", config.get("batch_size")),
        ("Learning rate", config.get("learning_rate")),
        ("Random seed", config.get("seed")),
    )
    lines.extend(f"{label} {value}" for label, value in training_fields if value is not None)
    for label, key in (("Initial MSE", "initial_training_mse"), ("Final MSE", "final_training_mse")):
        value = metadata.get(key)
        if value is not None:
            lines.append(f"{label} {value:.4f}")

    lines.extend(["", "Validation", "----------"])
    if validation is None:
        lines.append("Status Pending")
    else:
        lines.extend([
            "Status Complete",
            f"Days {validation['days']}",
            f"Examples {validation['examples']}",
            f"MSE {validation['mse']:.4f}",
            f"MAE {validation['mae']:.4f} incidents per district per forecast window",
        ])

    lines.extend(["", "MSE averages squared errors. MAE averages absolute errors."])
    trials = metadata.get("tuning_trials")

    if trials:
        lines.extend([
            "",
            "Grid search",
            "-----------",
            f"Selected trial {metadata['selected_trial']}"
        ])

        duration = metadata.get("tuning_duration")

        if duration is not None:
            lines.append(
                f"Total duration: {timedelta(seconds=round(duration))}"
            )

        for trial in trials:
            settings = ", ".join(
                f"{name}={value}"
                for name, value in trial["settings"].items()
            )

            line = (
                f"Trial {trial['trial']}  {settings}  "
                f"MSE {trial['validation_mse']:.4f}  "
                f"MAE {trial['validation_mae']:.4f}"
            )

            if "duration" in trial:
                line += f"  Duration {trial['duration']:.2f}s"

            lines.append(line)
        
    report_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_report.txt")
    with TemporaryDirectory(dir=report_path.parent) as directory:
        temporary_report = Path(directory) / report_path.name
        temporary_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary_report.replace(report_path)
    return report_path
