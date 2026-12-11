"""Train or validate the district demand model on generated Assignment 2 days."""

import argparse
from pathlib import Path

import torch

from ers.dl.data_preprocessing import DISTRICT_COUNT, INPUT_SIZE, DataPreprocessor
from ers.dl.model import DemandModel
from ers.dl.model_trainer import ModelTrainer
from ers.dl.reporting import write_model_report
from ers.dl.validation import validation_scenarios
from ers.scenario_loader import read_csv, read_json


def training_scenarios(directory: Path) -> list[Path]:
    # Use training rows from the split file. Without one, use all scenario folders.
    splits = directory / "splits.csv"
    if splits.is_file():
        return [directory / row["scenario"] for row in read_csv(splits) if row["split"] == "training"]
    return sorted(path for path in directory.glob("Scenario*") if path.is_dir())


def run_validation(scenarios_dir: Path, checkpoint_path: Path) -> None:
    # Use a public city graph from the validation split to map locations to districts.
    scenarios = validation_scenarios(scenarios_dir)
    city_graph = read_json(scenarios[0] / "city_graph.json")
    trainer, config = ModelTrainer.from_checkpoint(checkpoint_path, city_graph=city_graph)

    X_val, y_val = trainer.prepare_validation_data(scenarios_dir, config["prediction_window"])
    mse, mae = trainer.validate(X_val, y_val)

    print(f"Validated {len(X_val)} examples from {len(scenarios)} days.")
    if trainer.checkpoint_training_mse is not None:
        print(f"Checkpoint training MSE {trainer.checkpoint_training_mse:.4f}")
    print(f"Validation MSE {mse:.4f}")
    print(f"Validation MAE {mae:.4f} incidents per district per forecast window")
    report_path = write_model_report(
        checkpoint_path, trainer.checkpoint_metadata,
        validation={"days": len(scenarios), "examples": len(X_val), "mse": mse, "mae": mae},
    )
    print(f"Saved the report to {report_path}.")


def main():
    # 1. Read the phase and paths from the command line.
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("train", "validate"), default="train",
                        help="Phase to run. The default is train.")
    parser.add_argument("--scenarios-dir", type=Path, default=root / "data/assignment_2/scenarios",
                        help="Directory containing generated days and any splits.csv.")
    default_checkpoint = root / "outputs/assignment_2/demand_model.pt"
    parser.add_argument("--output", type=Path, default=default_checkpoint,
                        help="Path to write the checkpoint during training.")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint,
                        help="Path to the saved checkpoint for validation.")
    args = parser.parse_args()

    if args.phase == "validate":
        try:
            run_validation(args.scenarios_dir, args.checkpoint)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        return

    # 2. Load the training settings and select the days to use.
    config = read_json(Path(__file__).with_name("config.json"))
    if (config["input_size"], config["output_size"]) != (INPUT_SIZE, DISTRICT_COUNT):
        parser.error(f"The model needs {INPUT_SIZE} inputs and {DISTRICT_COUNT} district outputs.")
    scenarios = training_scenarios(args.scenarios_dir)
    if not scenarios:
        parser.error(f"No training scenarios found in {args.scenarios_dir}.")

    # 3. Set up preprocessing with the shared city map and initialize the model.
    city_graph = read_json(scenarios[0] / "city_graph.json")
    preprocessor = DataPreprocessor(city_graph)
    torch.manual_seed(config["seed"])
    model = DemandModel(hidden_size=config["hidden_size"],
                        input_size=config["input_size"])
    trainer = ModelTrainer(model, preprocessor)

    # 4. Build the incident histories and the future district counts to predict.
    incident_days = (read_csv(path / "incidents.csv") for path in scenarios)
    X_train, y_train = trainer.prepare_data(incident_days, config["prediction_window"])
    if len(X_train) == 0:
        parser.error("The training days contain no complete prediction windows.")
    print(f"Training on {len(X_train)} examples from {len(scenarios)} days.")

    # 5. Train the model and measure the training error before and after.
    with torch.no_grad():
        initial_loss = trainer.loss_function(model(X_train), y_train).item()

    trainer.train(X_train, y_train, epochs=config["epochs"], learning_rate=config["learning_rate"],
                  batch_size=config["batch_size"], seed=config["seed"])

    with torch.no_grad():
        final_loss = trainer.loss_function(model(X_train), y_train).item()

    print(f"Training MSE went from {initial_loss:.4f} to {final_loss:.4f}.")

    # 6. Save the trained weights, settings, and training results.
    metadata = {
        "config": config,
        "training_scenarios": [path.name for path in scenarios],
        "training_examples": len(X_train),
        "initial_training_mse": initial_loss,
        "final_training_mse": final_loss,
    }
    trainer.save_model(args.output, metadata)
    print(f"Saved the trained checkpoint to {args.output}.")
    report_path = write_model_report(args.output, metadata)
    print(f"Saved the report to {report_path}.")


if __name__ == "__main__":
    main()

